"""Architecture and DDIM sampler extracted from diffusion_new_data.py.

Importing this module does not load data or start training.
"""

import numbers

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Layer, Dropout, Concatenate, Input, Dense, Conv2D,
    Conv2DTranspose, LeakyReLU, BatchNormalization,
)
from tensorflow.keras.models import Model

# Use the same reference scale, in centimeters, for training and generation.
INTENSITY_REFERENCE_CM = 0.5067

def noise_std_cm(images):
    """Per-image population standard deviation, returned as [B, 1]."""
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    intensity = tf.math.reduce_std(images, axis=[1, 2, 3])
    return tf.stop_gradient(tf.reshape(intensity, (-1, 1)))


def createLowpassKernel(weights, inplace):
    weights = np.asarray(weights, dtype=np.float32)

    if not inplace:
        weights = np.convolve(
            weights, np.array([1.0, 1.0], dtype=np.float32)
        )

    weights = tf.convert_to_tensor(weights, dtype=tf.float32)

    # [K, 1] × [1, K] → [K, K]
    kernel = weights[:, None] * weights[None, :]

    return kernel / tf.reduce_sum(kernel)

class BasicConv(Layer):
    def __init__(self, filters, kernel_size=3, strides=1, padding="same",
            lrelu=True, use_bias=True, use_bn=False, groups=1,
            kernel_initializer="he_normal", bias_initializer="zeros",
            transpose=False, use_dropout=False, dropout_rate=0., **kwargs):
        super(BasicConv, self).__init__(**kwargs)

        if use_bias and use_bn:
            use_bias = False

        if transpose:
            self.conv = Conv2DTranspose(filters=filters, kernel_size=kernel_size, strides=strides,
                            padding=padding, use_bias=use_bias,
                            kernel_initializer=kernel_initializer, bias_initializer=bias_initializer)
        else:
            self.conv = Conv2D(filters=filters, kernel_size=kernel_size, strides=strides,
                        padding=padding, use_bias=use_bias, groups=groups,
                        kernel_initializer=kernel_initializer, bias_initializer=bias_initializer)

        if lrelu:
            self.activation = LeakyReLU(0.2)

        if use_bn:
            self.bn = BatchNormalization()

        if use_dropout and dropout_rate>0.:
            self.dropout = Dropout(dropout_rate)

    def call(self, inputs, training=None):
        x = self.conv(inputs)

        if hasattr(self, "bn"):
            x = self.bn(x, training=training)
        if hasattr(self, "activation"):
            x = self.activation(x)
        if hasattr(self, "dropout"):
            x = self.dropout(x, training=training)
        return x

class InterpolativeUpsampler(Layer):
    def __init__(self, filter, **kwargs):
        super(InterpolativeUpsampler, self).__init__(**kwargs)

        kernel = createLowpassKernel(filter, inplace=False)

        self.kernel = tf.constant(kernel[:,:,None,None])
        # kernel shape -> [kH, kW, 1, 1]

    def call(self, inputs):
        _,H,W,C = inputs.shape
        x = tf.reshape(
            tf.stack([inputs, tf.zeros_like(inputs)], axis=3),
            (-1, H, W*2, C)
        )

        _,H,W,C = x.shape
        x = tf.reshape(
            tf.stack([x, tf.zeros_like(x)], axis=2),
            (-1, H*2, W, C)
        )

        kernel = tf.tile(self.kernel, [1,1,C,1])
        # kernel shape -> [kH, kW, C, 1]

        x = tf.nn.depthwise_conv2d(x, kernel, strides=[1,1,1,1], padding="SAME")

        x = x * 4.0

        return x

class InterpolativeDownsampler(Layer):
    def __init__(self, filter, **kwargs):
        super(InterpolativeDownsampler, self).__init__(**kwargs)
        kernel = createLowpassKernel(filter, inplace=False)

        # kernel shape -> [H, W, in_channels, channel_multiplier]
        self.kernel = tf.constant(kernel[:,:,None,None])

    def call(self, inputs):
        _,H,W,C = inputs.shape

        # expand kernel to match channels
        kernel = tf.tile(self.kernel, [1,1,C,1])

        x = tf.nn.depthwise_conv2d(inputs, kernel, strides=[1,1,1,1], padding="SAME")

        x = x[:, ::2, ::2, :]

        return x

class ConditionDownsampleBlock(Layer):
    def __init__(self, filters, resamplingFilter=[1, 2, 1], **kwargs):
        super(ConditionDownsampleBlock, self).__init__(**kwargs)

        self.downsample = InterpolativeDownsampler(filter=resamplingFilter)

        self.conv = BasicConv(
            filters=filters,
            kernel_size=3,
            strides=1,
            padding="same",
            lrelu=True,
            use_bias=True,
            use_bn=False,
            kernel_initializer="he_normal",
            bias_initializer="zeros"
        )

    def call(self, inputs, training=None):
        x = self.downsample(inputs)
        x = self.conv(x, training=training)
        return x

class ConditionEncoder(Layer):
    def __init__(self, widthPerStage, resamplingFilter=[1, 2, 1], **kwargs):
        super(ConditionEncoder, self).__init__(**kwargs)

        self.extractor = BasicConv(
            filters=widthPerStage[-1],
            kernel_size=3,
            strides=1,
            padding="same",
            lrelu=True,
            use_bias=True,
            use_bn=False,
            kernel_initializer="he_normal",
            bias_initializer="zeros"
        )

        self.mainLayers = [
            ConditionDownsampleBlock(
                filters=widthPerStage[i],
                resamplingFilter=resamplingFilter
            )
            for i in range(-2, -2 - len(widthPerStage) + 1, -1)
        ]

    def call(self, inputs, training=None):
        x = self.extractor(inputs, training=training)

        res = [x]

        for layer in self.mainLayers:
            x = layer(x, training=training)
            res.append(x)

        return res

def _widths(values, name):
    result = tuple(values)
    if not result or any(isinstance(v, bool) or not isinstance(v, numbers.Integral)
                         or v <= 0 for v in result):
        raise ValueError(f"{name} must contain positive integers.")
    return result

def _validate(image_shape, widths, cards, blocks, dem_widths, expansion, time_dim):
    n = len(widths)
    if n < 2 or any(len(seq) != n for seq in (cards, blocks, dem_widths)):
        raise ValueError("At least two stages; all stage lists must have equal length.")
    if len(image_shape) != 3 or image_shape[-1] != 1:
        raise ValueError("image_shape must be (H, W, 1).")
    factor = 2 ** (n - 1)
    for side in image_shape[:2]:
        if not isinstance(side, numbers.Integral) or side <= 0 or side % factor:
            raise ValueError(f"Static height and width must be divisible by {factor}.")
    _widths((expansion, time_dim), "expansionFactor/time_dim")
    if time_dim < 4:
        raise ValueError("time_dim must be >= 4.")
    if any(w * expansion % c for w, c in zip(widths, cards)):
        raise ValueError("Expanded main feature channels must be divisible by cardinality.")

class D1TimeEmbedding(Layer):
    def __init__(self, dim=128, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.dense1 = Dense(dim * 4, kernel_initializer="he_normal")
        self.act = LeakyReLU(0.2)
        self.dense2 = Dense(dim, kernel_initializer="he_normal")

    def call(self, timesteps):
        timesteps = tf.cast(tf.reshape(timesteps, [-1]), tf.float32)
        half = self.dim // 2
        freqs = tf.exp(-np.log(10000.0) * tf.cast(tf.range(half), tf.float32)
                       / tf.cast(half - 1, tf.float32))
        args = timesteps[:, None] * freqs[None, :]
        x = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
        if self.dim % 2:
            x = tf.pad(x, [[0, 0], [0, 1]])
        return self.dense2(self.act(self.dense1(x)))

class D1TimeResidualBlock(Layer):
    """Same time-conditioned residual computation as the supplied r3 file."""
    def __init__(self, kernel_size, cardinality, expansion, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.cardinality = cardinality
        self.expansion = expansion
        self.time_act = LeakyReLU(0.2)

    def build(self, input_shape):
        channels = int(input_shape[0][-1])
        expanded = channels * self.expansion
        if expanded % self.cardinality:
            raise ValueError("Invalid grouped-convolution width.")
        self.conv1 = BasicConv(expanded, kernel_size=1, lrelu=True,
                               use_bias=True, kernel_initializer="he_normal")
        self.time_dense = Dense(expanded, kernel_initializer="he_normal")
        self.conv2 = BasicConv(expanded, kernel_size=self.kernel_size,
                               groups=self.cardinality, lrelu=True,
                               use_bias=True, kernel_initializer="he_normal")
        self.conv3 = BasicConv(channels, kernel_size=1, lrelu=False,
                               use_bias=False, kernel_initializer="zeros")
        super().build(input_shape)

    def call(self, inputs, training=None):
        x, t_emb = inputs
        h = self.conv1(x, training=training)
        t = self.time_dense(t_emb)
        t = tf.reshape(t, [tf.shape(t)[0], 1, 1, tf.shape(t)[-1]])
        h = self.time_act(h + t)
        h = self.conv2(h, training=training)
        return x + self.conv3(h, training=training)

class D1Transition(Layer):
    def __init__(self, channels, resampling_filter, up=False, **kwargs):
        super().__init__(**kwargs)
        sampler = InterpolativeUpsampler if up else InterpolativeDownsampler
        self.resampler = sampler(filter=resampling_filter)
        self.conv = BasicConv(channels, kernel_size=1, lrelu=False,
                              use_bias=False, kernel_initializer="he_normal")

    def call(self, inputs, training=None):
        return self.conv(self.resampler(inputs), training=training)

class D1DownStage(Layer):
    def __init__(self, next_channels, kernel_size, cardinality, blocks,
                 expansion, resampling_filter, **kwargs):
        super().__init__(**kwargs)
        self.blocks = [D1TimeResidualBlock(kernel_size, cardinality, expansion)
                       for _ in range(blocks)]
        self.transition = D1Transition(next_channels, resampling_filter)

    def call(self, inputs, training=None):
        x, t_emb = inputs
        for block in self.blocks:
            x = block([x, t_emb], training=training)
        return self.transition(x, training=training), x

class D1ConditionedStage(Layer):
    """Bottleneck or decoder: transition -> concat -> 3x3 fusion -> residuals."""
    def __init__(self, channels, kernel_size, cardinality, blocks,
                 expansion, resampling_filter, up=False, **kwargs):
        super().__init__(**kwargs)
        self.up = up
        if up:
            self.transition = D1Transition(channels, resampling_filter, up=True)
        self.concat = Concatenate(axis=-1)
        self.fuse = BasicConv(channels, kernel_size=3, strides=1,
                              padding="same", lrelu=True, use_bias=True,
                              use_bn=False, kernel_initializer="he_normal")
        self.blocks = [D1TimeResidualBlock(kernel_size, cardinality, expansion)
                       for _ in range(blocks)]

    def call(self, inputs, training=None):
        # Separate arities avoid mixing None and Tensor entries in Keras calls.
        if self.up:
            x, dem_feature, skip, t_emb = inputs
            x = self.transition(x, training=training)
            features = [x, dem_feature, skip]
        else:
            x, dem_feature, t_emb = inputs
            features = [x, dem_feature]
        x = self.fuse(self.concat(features), training=training)
        for block in self.blocks:
            x = block([x, t_emb], training=training)
        return x

class D1ConditionalDiffusionDenoiser(Model):
    def __init__(self, widths, cards, blocks, expansion, kernel_size,
                 resampling_filter, time_dim, dem_widths,
                 intensity_reference_cm=INTENSITY_REFERENCE_CM, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(intensity_reference_cm) or intensity_reference_cm <= 0:
            raise ValueError("intensity_reference_cm must be finite and positive.")
        self.intensity_reference_cm = float(intensity_reference_cm)
        self.dem_widths = tuple(dem_widths)
        self.widths = tuple(widths)
        # ConditionEncoder consumes widths backwards; outputs stay high-to-low.
        self.dem_encoder = ConditionEncoder(
            widthPerStage=tuple(reversed(dem_widths)),
            resamplingFilter=resampling_filter, name="dem_encoder")
        self.concat = Concatenate(axis=-1)
        self.extractor = BasicConv(widths[0], kernel_size=1, lrelu=True,
                                   use_bias=True, kernel_initializer="he_normal")
        self.time_mlp = D1TimeEmbedding(time_dim)
        self.down_stages = [
            D1DownStage(widths[i + 1], kernel_size, cards[i], blocks[i],
                        expansion, resampling_filter, name=f"down_{i}")
            for i in range(len(widths) - 1)]
        self.bottleneck = D1ConditionedStage(
            widths[-1], kernel_size, cards[-1], blocks[-1], expansion,
            resampling_filter, up=False, name="bottleneck")
        self.up_stages = [
            D1ConditionedStage(widths[i], kernel_size, cards[i], blocks[i],
                               expansion, resampling_filter, up=True,
                               name=f"up_{i}")
            for i in range(len(widths) - 2, -1, -1)]
        self.output_layer = Conv2D(1, 1, padding="same", use_bias=False,
                                   kernel_initializer="zeros", name="prediction")

    def call(self, inputs, training=None):
        x_t, dem, timesteps, intensity_cm = inputs
        t_emb = self.time_mlp(timesteps)
        dem_features = self.dem_encoder(dem, training=training)
        intensity_map = tf.ones_like(x_t[..., :1]) * tf.reshape(
            tf.cast(intensity_cm, x_t.dtype)
            / tf.cast(self.intensity_reference_cm, x_t.dtype),
            (-1, 1, 1, 1),
        )
        x = self.extractor(self.concat([x_t, dem, intensity_map]), training=training)
        skips = []
        # No independent DEM reinjection on the descending path in D1.
        for stage in self.down_stages:
            x, skip = stage([x, t_emb], training=training)
            skips.append(skip)
        x = self.bottleneck([x, dem_features[-1], t_emb], training=training)
        for j, stage in enumerate(self.up_stages):
            i = len(self.down_stages) - 1 - j
            x = stage([x, dem_features[i], skips[i], t_emb], training=training)
        return self.output_layer(x)

def build_diffusion_denoiser(image_shape=(128, 128, 1), time_dim=128, widthPerStage=(64, 96, 128, 128, 256, 256), cardinalityPerStage=(4, 4, 4, 2, 1, 1), blocksPerStage=(2, 2, 2, 2, 1, 1), expansionFactor=2, kernelSize=3, resamplingFilter=(1, 2, 1), name='diffusion_d1_highlow', dem_widths=(64, 96, 128, 128, 256, 256), intensity_reference_cm=INTENSITY_REFERENCE_CM):
    """NO.3 with an additional [B, 1] standard-deviation condition in cm."""
    widths = _widths(widthPerStage, 'widthPerStage')
    cards = _widths(cardinalityPerStage, 'cardinalityPerStage')
    blocks = _widths(blocksPerStage, 'blocksPerStage')
    dem_widths = _widths(dem_widths, 'dem_widths')
    _validate(tuple(image_shape), widths, cards, blocks, dem_widths, expansionFactor, time_dim)
    _widths((kernelSize,), 'kernelSize')
    if kernelSize % 2 == 0:
        raise ValueError('Use an odd residual kernel size.')
    x_t = Input(shape=image_shape, name='noisy_residual')
    dem = Input(shape=image_shape, name='dem')
    t = Input(shape=(), dtype=tf.int32, name='timestep')
    intensity = Input(shape=(1,), name='noise_std_cm')
    core = D1ConditionalDiffusionDenoiser(widths, cards, blocks, expansionFactor, kernelSize, tuple(resamplingFilter), time_dim, dem_widths, intensity_reference_cm=intensity_reference_cm, name='d1_core')
    prediction = core([x_t, dem, t, intensity])
    return Model([x_t, dem, t, intensity], prediction, name=name)

# %% 07 - Original diffusion schedule and training wrapper
def make_beta_schedule(num_timesteps, schedule="cosine",
                       beta_start=1e-4, beta_end=2e-2,
                       cosine_s=0.008):
    """Build a DDPM beta schedule."""
    if schedule == "linear":
        return tf.linspace(
            tf.cast(beta_start, tf.float32),
            tf.cast(beta_end, tf.float32),
            num_timesteps,
        )

    if schedule != "cosine":
        raise ValueError("schedule must be 'cosine' or 'linear'.")

    steps = np.arange(num_timesteps + 1, dtype=np.float64)
    x = steps / float(num_timesteps)
    alphas_cumprod = np.cos(
        ((x + cosine_s) / (1.0 + cosine_s)) * np.pi * 0.5
    ) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = np.clip(betas, 1e-5, 0.999)
    return tf.constant(betas, dtype=tf.float32)

class ConditionalDDPM(Model):
    """
    Conditional diffusion wrapper.

    Expected data format:
        data = (real_images, condition_images)

    For this project:
        real_images      : LOS-equivalent InSAR noise in cm, [B,H,W,1]
        condition_images : normalized DEM patch, [B,H,W,1]

    The per-image standard deviation is passed to the denoiser as a
    fourth input, [x_t, condition_images, timesteps, intensity_cm].
    """
    def __init__(self, denoiser, timesteps=1000, beta_schedule="cosine",
                 beta_start=1e-4, beta_end=2e-2,
                 prediction_type="epsilon", loss_type="mse",
                 huber_delta=1.0, use_ema=True, ema_decay=0.999,
                 clip_denoised=None, dem_rank_weight=0.0,
                 dem_rank_margin=0.01, dem_rank_snr_max=1.0, **kwargs):
        super().__init__(**kwargs)
        if prediction_type not in ["epsilon", "v"]:
            raise ValueError("prediction_type must be 'epsilon' or 'v'.")
        if loss_type not in ["mse", "huber"]:
            raise ValueError("loss_type must be 'mse' or 'huber'.")

        self.denoiser = denoiser
        self.timesteps = int(timesteps)
        self.prediction_type = prediction_type
        self.loss_type = loss_type
        self.huber_delta = float(huber_delta)
        self.clip_denoised = clip_denoised
        self.dem_rank_weight = float(dem_rank_weight)
        self.dem_rank_margin = float(dem_rank_margin)
        self.dem_rank_snr_max = float(dem_rank_snr_max)
        if not np.isfinite(self.dem_rank_weight) or self.dem_rank_weight < 0:
            raise ValueError("dem_rank_weight must be finite and >= 0.")
        if not np.isfinite(self.dem_rank_margin) or self.dem_rank_margin < 0:
            raise ValueError("dem_rank_margin must be finite and >= 0.")
        if not np.isfinite(self.dem_rank_snr_max) or self.dem_rank_snr_max <= 0:
            raise ValueError("dem_rank_snr_max must be finite and > 0.")

        betas = make_beta_schedule(
            self.timesteps,
            schedule=beta_schedule,
            beta_start=beta_start,
            beta_end=beta_end,
        )
        alphas = 1.0 - betas
        alphas_cumprod = tf.math.cumprod(alphas, axis=0)

        self.betas = tf.Variable(betas, trainable=False, name="betas")
        self.alphas = tf.Variable(alphas, trainable=False, name="alphas")
        self.alphas_cumprod = tf.Variable(
            alphas_cumprod, trainable=False, name="alphas_cumprod"
        )
        self.sqrt_alphas_cumprod = tf.Variable(
            tf.sqrt(alphas_cumprod),
            trainable=False,
            name="sqrt_alphas_cumprod",
        )
        self.sqrt_one_minus_alphas_cumprod = tf.Variable(
            tf.sqrt(1.0 - alphas_cumprod),
            trainable=False,
            name="sqrt_one_minus_alphas_cumprod",
        )

        self.use_ema = use_ema
        self.ema_decay = tf.Variable(
            float(ema_decay), trainable=False, dtype=tf.float32,
            name="ema_decay"
        )
        self.denoiser_ema_weights = None

        self.optimizer_ = None
        self.loss_fn = None

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.mse_tracker = tf.keras.metrics.Mean(name="mse")
        self.mae_tracker = tf.keras.metrics.Mean(name="mae")
        self.x0_mae_tracker = tf.keras.metrics.Mean(name="x0_mae")
        self.base_loss_tracker = tf.keras.metrics.Mean(name="base_loss")
        self.dem_rank_tracker = tf.keras.metrics.Mean(name="dem_rank_loss")
        self.dem_gap_tracker = tf.keras.metrics.Mean(name="dem_error_gap")
        self.dem_fraction_tracker = tf.keras.metrics.Mean(name="dem_rank_fraction")

    def compile(self, optimizer, loss_fn=None, **kwargs):
        super().compile(optimizer=optimizer, **kwargs)
        self.optimizer_ = optimizer
        self.loss_fn = loss_fn

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.mse_tracker,
            self.mae_tracker,
            self.x0_mae_tracker,
            self.base_loss_tracker,
            self.dem_rank_tracker,
            self.dem_gap_tracker,
            self.dem_fraction_tracker,
        ]

    def call(self, inputs, training=False):
        return self.denoiser(inputs, training=training)

    def _unpack_data(self, data):
        if isinstance(data, dict):
            if "arr" in data and "dem" in data:
                return data["arr"], data["dem"]
            if "image" in data and "condition" in data:
                return data["image"], data["condition"]
            if "real" in data and "condition" in data:
                return data["real"], data["condition"]
            raise ValueError(
                "Dictionary data must contain ('arr', 'dem'), "
                "('image', 'condition'), or ('real', 'condition')."
            )

        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                if not isinstance(data[0], (tuple, list)):
                    return data[0], data[1]
                if len(data[0]) == 2:
                    return data[0][0], data[0][1]

        raise ValueError(
            "Unsupported data format. Expected "
            "(real_images, condition_images) or a dictionary."
        )

    def _extract(self, values, timesteps):
        values = tf.gather(values, timesteps)
        return tf.reshape(values, [tf.shape(timesteps)[0], 1, 1, 1])

    def q_sample(self, x0, timesteps, noise):
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps)
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps
        )
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    def _target_from_noise(self, x0, timesteps, noise):
        if self.prediction_type == "epsilon":
            return noise

        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps)
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps
        )
        return sqrt_alpha * noise - sqrt_one_minus * x0

    def _prediction_to_x0_eps(self, x_t, timesteps, prediction):
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps)
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps
        )

        if self.prediction_type == "epsilon":
            eps = prediction
            x0 = (x_t - sqrt_one_minus * eps) / tf.maximum(sqrt_alpha, 1e-8)
        else:
            v = prediction
            x0 = sqrt_alpha * x_t - sqrt_one_minus * v
            eps = sqrt_one_minus * x_t + sqrt_alpha * v

        if self.clip_denoised is not None:
            clip = tf.cast(self.clip_denoised, x0.dtype)
            x0 = tf.clip_by_value(x0, -clip, clip)

        return x0, eps

    def _loss(self, target, prediction):
        mse = tf.reduce_mean(tf.square(target - prediction))
        mae = tf.reduce_mean(tf.abs(target - prediction))

        if self.loss_fn is not None:
            loss = self.loss_fn(target, prediction)
            return loss, mse, mae

        if self.loss_type == "huber":
            err = target - prediction
            abs_err = tf.abs(err)
            delta = tf.cast(self.huber_delta, err.dtype)
            quadratic = tf.minimum(abs_err, delta)
            linear = abs_err - quadratic
            loss = tf.reduce_mean(0.5 * tf.square(quadratic) + delta * linear)
            return loss, mse, mae

        return mse, mse, mae

    def _dem_rank_loss(self, x_t, conditions, timesteps, target,
                       prediction, intensity_cm, training):
        # Weight zero preserves the original forward path and random draws.
        zero = tf.constant(0.0, dtype=tf.float32)
        if self.dem_rank_weight == 0.0:
            return zero, zero, zero

        batch_size = tf.shape(conditions)[0]

        def compare_conditions():
            shift = (tf.random.uniform([], 1, batch_size, dtype=tf.int32)
                     if training else tf.constant(1, tf.int32))
            wrong_conditions = tf.roll(conditions, shift=shift, axis=0)
            alpha_bar = tf.gather(self.alphas_cumprod, timesteps)
            snr = alpha_bar / tf.maximum(1.0 - alpha_bar, 1e-8)
            distinct = tf.reduce_any(
                tf.not_equal(conditions, wrong_conditions), axis=[1, 2, 3]
            )
            eligible = tf.logical_and(snr < self.dem_rank_snr_max, distinct)
            indices = tf.reshape(tf.where(eligible), [-1])
            count = tf.cast(tf.size(indices), tf.float32)

            def evaluate_wrong():
                wrong_prediction = self.denoiser(
                    [tf.gather(x_t, indices),
                     tf.gather(wrong_conditions, indices),
                     tf.gather(timesteps, indices),
                     tf.gather(intensity_cm, indices)],
                    training=training,
                )
                selected_target = tf.cast(tf.gather(target, indices), tf.float32)
                correct = tf.cast(tf.gather(prediction, indices), tf.float32)
                wrong = tf.cast(wrong_prediction, tf.float32)
                true_error = tf.reduce_mean(
                    tf.square(selected_target - correct), axis=[1, 2, 3]
                )
                wrong_error = tf.reduce_mean(
                    tf.square(selected_target - wrong), axis=[1, 2, 3]
                )
                gap = wrong_error - true_error
                # Both branches receive gradients; hinge stops once margin is met.
                rank = tf.nn.relu(self.dem_rank_margin - gap)
                return tf.reduce_mean(rank), tf.reduce_mean(gap), count

            return tf.cond(
                tf.size(indices) > 0, evaluate_wrong,
                lambda: (zero, zero, zero),
            )

        return tf.cond(
            batch_size > 1, compare_conditions,
            lambda: (zero, zero, zero),
        )

    def train_step(self, data):
        real_images, condition_images = self._unpack_data(data)
        intensity_cm = noise_std_cm(real_images)
        batch_size = tf.shape(real_images)[0]
        timesteps = tf.random.uniform(
            shape=[batch_size],
            minval=0,
            maxval=self.timesteps,
            dtype=tf.int32,
        )
        noise = tf.random.normal(tf.shape(real_images), dtype=real_images.dtype)
        x_t = self.q_sample(real_images, timesteps, noise)
        target = self._target_from_noise(real_images, timesteps, noise)

        with tf.GradientTape() as tape:
            prediction = self.denoiser(
                [x_t, condition_images, timesteps, intensity_cm],
                training=True,
            )
            base_loss, mse, mae = self._loss(target, prediction)
            rank_loss, dem_gap, rank_count = self._dem_rank_loss(
                x_t, condition_images, timesteps, target, prediction, intensity_cm,
                training=True
            )
            loss = base_loss + self.dem_rank_weight * rank_loss

        grads = tape.gradient(loss, self.denoiser.trainable_variables)
        self.optimizer_.apply_gradients(
            zip(grads, self.denoiser.trainable_variables)
        )
        self.update_denoiser_ema()

        x0_pred, _ = self._prediction_to_x0_eps(x_t, timesteps, prediction)
        x0_mae = tf.reduce_mean(tf.abs(real_images - x0_pred))

        self.loss_tracker.update_state(loss)
        self.mse_tracker.update_state(mse)
        self.mae_tracker.update_state(mae)
        self.x0_mae_tracker.update_state(x0_mae)
        self.base_loss_tracker.update_state(base_loss)
        self.dem_rank_tracker.update_state(rank_loss, sample_weight=rank_count)
        self.dem_gap_tracker.update_state(dem_gap, sample_weight=rank_count)
        self.dem_fraction_tracker.update_state(
            tf.math.divide_no_nan(rank_count, tf.cast(batch_size, tf.float32)),
            sample_weight=tf.cast(batch_size, tf.float32),
        )

        return {
            "loss": self.loss_tracker.result(),
            "mse": self.mse_tracker.result(),
            "mae": self.mae_tracker.result(),
            "x0_mae": self.x0_mae_tracker.result(),
            "base_loss": self.base_loss_tracker.result(),
            "dem_rank_loss": self.dem_rank_tracker.result(),
            "dem_error_gap": self.dem_gap_tracker.result(),
            "dem_rank_fraction": self.dem_fraction_tracker.result(),
        }

    def test_step(self, data):
        real_images, condition_images = self._unpack_data(data)
        intensity_cm = noise_std_cm(real_images)
        batch_size = tf.shape(real_images)[0]
        timesteps = tf.random.uniform(
            shape=[batch_size],
            minval=0,
            maxval=self.timesteps,
            dtype=tf.int32,
        )
        noise = tf.random.normal(tf.shape(real_images), dtype=real_images.dtype)
        x_t = self.q_sample(real_images, timesteps, noise)
        target = self._target_from_noise(real_images, timesteps, noise)

        prediction = self.denoiser(
            [x_t, condition_images, timesteps, intensity_cm],
            training=False,
        )
        base_loss, mse, mae = self._loss(target, prediction)
        rank_loss, dem_gap, rank_count = self._dem_rank_loss(
            x_t, condition_images, timesteps, target, prediction, intensity_cm,
            training=False
        )
        loss = base_loss + self.dem_rank_weight * rank_loss
        x0_pred, _ = self._prediction_to_x0_eps(x_t, timesteps, prediction)
        x0_mae = tf.reduce_mean(tf.abs(real_images - x0_pred))

        self.loss_tracker.update_state(loss)
        self.mse_tracker.update_state(mse)
        self.mae_tracker.update_state(mae)
        self.x0_mae_tracker.update_state(x0_mae)
        self.base_loss_tracker.update_state(base_loss)
        self.dem_rank_tracker.update_state(rank_loss, sample_weight=rank_count)
        self.dem_gap_tracker.update_state(dem_gap, sample_weight=rank_count)
        self.dem_fraction_tracker.update_state(
            tf.math.divide_no_nan(rank_count, tf.cast(batch_size, tf.float32)),
            sample_weight=tf.cast(batch_size, tf.float32),
        )

        return {
            "loss": self.loss_tracker.result(),
            "mse": self.mse_tracker.result(),
            "mae": self.mae_tracker.result(),
            "x0_mae": self.x0_mae_tracker.result(),
            "base_loss": self.base_loss_tracker.result(),
            "dem_rank_loss": self.dem_rank_tracker.result(),
            "dem_error_gap": self.dem_gap_tracker.result(),
            "dem_rank_fraction": self.dem_fraction_tracker.result(),
        }

    def initialize_denoiser_ema(self):
        if not self.use_ema:
            return

        if self.denoiser_ema_weights is not None:
            return

        if len(self.denoiser.weights) == 0:
            raise ValueError(
                "Denoiser has no weights yet. Call denoiser once before "
                "initializing EMA weights."
            )

        self.denoiser_ema_weights = [
            tf.Variable(
                tf.identity(w),
                trainable=False,
                dtype=w.dtype,
                name=f"ema_{w.name.replace('/', '_').replace(':', '_')}",
            )
            for w in self.denoiser.weights
        ]

    def update_denoiser_ema(self):
        if not self.use_ema:
            return

        if self.denoiser_ema_weights is None:
            self.initialize_denoiser_ema()

        decay = tf.cast(self.ema_decay, tf.float32)
        for ema_w, w in zip(self.denoiser_ema_weights, self.denoiser.weights):
            ema_w.assign(decay * ema_w + (1.0 - decay) * tf.cast(w, ema_w.dtype))

    def save_denoiser_ema_weights(self, filepath):
        if (not self.use_ema) or (self.denoiser_ema_weights is None):
            raise ValueError("EMA weights are not initialized.")

        current_weights = self._use_ema_weights()
        try:
            self.denoiser.save_weights(filepath)
        finally:
            self._restore_weights(current_weights)

    def _use_ema_weights(self):
        if (not self.use_ema) or (self.denoiser_ema_weights is None):
            return None

        current_weights = [tf.identity(w) for w in self.denoiser.weights]
        for w, ema_w in zip(self.denoiser.weights, self.denoiser_ema_weights):
            w.assign(ema_w)
        return current_weights

    def _restore_weights(self, current_weights):
        if current_weights is None:
            return

        for w, old_w in zip(self.denoiser.weights, current_weights):
            w.assign(old_w)

    def generate(self, dem, intensity_cm, sampling_steps=100, eta=0.0, initial_noise=None,
                 use_ema=True, clip_denoised=None):
        """
        Generate one noise image per DEM, with intensity_cm shaped [B, 1].
        Initial noise remains standard Gaussian, independent of intensity_cm.
        """
        dem = tf.convert_to_tensor(dem, dtype=tf.float32)
        intensity_cm = tf.ensure_shape(
            tf.convert_to_tensor(intensity_cm, dtype=dem.dtype), [None, 1]
        )
        tf.debugging.assert_equal(
            tf.shape(intensity_cm)[0], tf.shape(dem)[0],
            message="Provide one intensity_cm value per DEM image.",
        )
        tf.debugging.assert_all_finite(intensity_cm, "intensity_cm must be finite.")
        tf.debugging.assert_non_negative(intensity_cm, "intensity_cm must be >= 0.")

        if initial_noise is None:
            x = tf.random.normal(tf.shape(dem), dtype=dem.dtype)
        else:
            x = tf.convert_to_tensor(initial_noise, dtype=dem.dtype)

        current_weights = self._use_ema_weights() if use_ema else None
        try:
            x = self._ddim_sample(
                x=x,
                dem=dem,
                intensity_cm=intensity_cm,
                sampling_steps=sampling_steps,
                eta=eta,
                clip_denoised=clip_denoised,
            )
        finally:
            self._restore_weights(current_weights)

        return x

    def _ddim_sample(self, x, dem, intensity_cm, sampling_steps=100, eta=0.0,
                     clip_denoised=None):
        sampling_steps = min(int(sampling_steps), self.timesteps)
        if sampling_steps <= 0:
            raise ValueError("sampling_steps must be positive.")

        steps = np.round(
            np.linspace(self.timesteps - 1, 0, sampling_steps)
        ).astype(np.int32)
        steps = np.unique(steps)[::-1]

        old_clip = self.clip_denoised
        if clip_denoised is not None:
            self.clip_denoised = clip_denoised

        try:
            batch_size = tf.shape(dem)[0]

            for idx, step in enumerate(steps):
                t = tf.fill([batch_size], tf.cast(step, tf.int32))
                pred = self.denoiser([x, dem, t, intensity_cm], training=False)
                x0, eps = self._prediction_to_x0_eps(x, t, pred)

                if idx == len(steps) - 1:
                    x = x0
                    continue

                prev_step = int(steps[idx + 1])
                alpha_t = tf.gather(self.alphas_cumprod, step)
                alpha_prev = tf.gather(self.alphas_cumprod, prev_step)

                eta_t = tf.cast(eta, x.dtype)
                sigma = eta_t * tf.sqrt(
                    tf.maximum(
                        (1.0 - alpha_prev)
                        / tf.maximum(1.0 - alpha_t, 1e-8)
                        * (1.0 - alpha_t / tf.maximum(alpha_prev, 1e-8)),
                        0.0,
                    )
                )
                noise = tf.random.normal(tf.shape(x), dtype=x.dtype)
                direction_scale = tf.sqrt(
                    tf.maximum(1.0 - alpha_prev - tf.square(sigma), 0.0)
                )
                x = (
                    tf.sqrt(alpha_prev) * x0
                    + direction_scale * eps
                    + sigma * noise
                )
        finally:
            self.clip_denoised = old_clip

        return x

