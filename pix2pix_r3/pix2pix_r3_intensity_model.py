"""Pix2Pix-R3 intensity-guided generator architecture, without training code."""

from tensorflow.keras.layers import Layer, Dropout, Concatenate, Input
from tensorflow.keras.layers import Dense, Conv2D, Conv2DTranspose, LeakyReLU, BatchNormalization
from tensorflow.keras.models import Model
import tensorflow as tf
import numpy as np

INTENSITY_REFERENCE_CM = 0.5067

def noise_std_cm(images):
    """One spatial population standard deviation per image, shaped [B, 1]."""
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    intensity = tf.math.reduce_std(images, axis=[1, 2, 3])
    return tf.stop_gradient(tf.reshape(intensity, (-1, 1)))


class IntensityScaledLatent(Layer):
    """Scale a standard Gaussian input by s / s_ref without learned parameters."""
    def __init__(self, reference_cm=INTENSITY_REFERENCE_CM, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(reference_cm) or reference_cm <= 0:
            raise ValueError("reference_cm must be finite and positive")
        self.reference_cm = float(reference_cm)

    def call(self, inputs):
        z, intensity = inputs
        scale_shape = (-1,) + (1,) * (len(z.shape) - 1)
        scale = tf.reshape(tf.cast(intensity, z.dtype), scale_shape)
        return z * (scale / tf.cast(self.reference_cm, z.dtype))

    def get_config(self):
        return {**super().get_config(), "reference_cm": self.reference_cm}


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

class ResidualBlock(Layer):
    def __init__(self, kernelSize, cardinality, expansionFactor, **kwargs):
        super(ResidualBlock, self).__init__(**kwargs)

        self.kernelSize = kernelSize
        self.cardinality = cardinality
        self.expansionFactor = expansionFactor

    def build(self, input_shape):
        inputDim = input_shape[-1]

        expandedDim = inputDim * self.expansionFactor
        assert expandedDim % self.cardinality == 0

        self.conv1 = BasicConv(filters=expandedDim, kernel_size=1, strides=1,
                    padding="same", lrelu=True, use_bias=True,
                    kernel_initializer="he_normal", bias_initializer="zeros")
        self.conv2 = BasicConv(filters=expandedDim, kernel_size=self.kernelSize, strides=1,
                    padding="same", groups=self.cardinality, lrelu=True, use_bias=True,
                    kernel_initializer="he_normal", bias_initializer="zeros")
        self.conv3 = BasicConv(filters=inputDim, kernel_size=1, strides=1, padding="same",
                    lrelu=False, use_bias=False, kernel_initializer="zeros")

    def call(self, inputs, training=None):
        x = self.conv1(inputs, training=training)
        x = self.conv2(x, training=training)
        x = self.conv3(x, training=training)
        return inputs + x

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

class UpsampleLayer(Layer):
    def __init__(self, filters, resamplingFilter, **kwargs):
        super(UpsampleLayer, self).__init__(**kwargs)

        self.resampler = InterpolativeUpsampler(filter=resamplingFilter)
        self.filters = filters

    def build(self, input_shape):
        input_dim = input_shape[-1]
        if input_dim != self.filters:
            self.conv = BasicConv(filters=self.filters, kernel_size=1, strides=1, padding="same",
                        lrelu=False, use_bias=False, kernel_initializer="he_normal")

    def call(self, inputs, training=None):
        if hasattr(self, "conv"):
            inputs = self.conv(inputs, training=training)
        x = self.resampler(inputs)
        return x

class DownsampleLayer(Layer):
    def __init__(self, filters, resamplingFilter, **kwargs):
        super(DownsampleLayer, self).__init__(**kwargs)

        self.resampler = InterpolativeDownsampler(resamplingFilter)
        self.filters = filters

    def build(self, input_shape):
        input_dim = input_shape[-1]
        if input_dim !=self.filters:
            self.conv = BasicConv(filters=self.filters, kernel_size=1, strides=1, padding="same",
                        lrelu=False, use_bias=False, kernel_initializer="he_normal")

    def call(self, inputs, training=None):
        x = self.resampler(inputs)
        if hasattr(self, "conv"):
            x = self.conv(x, training=training)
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

class GenerativeBasis(Layer):
    def __init__(self, units, use_bias=False,
            kernel_initializer="he_normal",
            bias_initializer="zeros", **kwargs):
        super(GenerativeBasis, self).__init__(**kwargs)

        self.units = units

        self.dense = Dense(units=units, use_bias=use_bias,
                    kernel_initializer=kernel_initializer,
                    bias_initializer=bias_initializer)

    def build(self, input_shape):
        self.basis = self.add_weight(shape=(4, 4, self.units),
                        initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=1.0),
                        trainable=True)

    def call(self, inputs, training=None):
        x = self.dense(inputs)
        x = tf.reshape(x, (-1, 1, 1, self.units))
        x = self.basis[None,:,:,:] * x

        return x

class GeneratorStage(Layer):
    def __init__(self, units, kernelSize, cardinality, numOfBlocks, expansionFactor, resamplingFilter=None, **kwargs):
        super(GeneratorStage, self).__init__(**kwargs)
        if resamplingFilter is None:
            self.transitionLayer = GenerativeBasis(units=units)
        else:
            self.transitionLayer = UpsampleLayer(filters=units, resamplingFilter=resamplingFilter)

        self.concat = Concatenate(axis=-1)
        self.fuse = BasicConv(filters=units, kernel_size=1, strides=1, padding="same", lrelu=True, use_bias=True)

        self.layers = [ResidualBlock(kernelSize, cardinality, expansionFactor) for _ in range(numOfBlocks)]

    def call(self, inputs, dem_feature, training=None):
        x = self.transitionLayer(inputs, training=training)

        x = self.concat([x, dem_feature])
        x = self.fuse(x, training=training)

        for layer in self.layers:
            x = layer(x, training=training)
        return x

class SpatialUNetGeneratorStage(Layer):
    def __init__(self, units, kernelSize, cardinality, numOfBlocks,
                 expansionFactor, resamplingFilter=None, **kwargs):
        super().__init__(**kwargs)

        if resamplingFilter is not None:
            self.transitionLayer = UpsampleLayer(filters=units, resamplingFilter=resamplingFilter)

        self.concat = Concatenate(axis=-1)
        self.fuse = BasicConv(filters=units, kernel_size=3, strides=1, padding="same", lrelu=True, use_bias=True)

        self.layers = [ResidualBlock(kernelSize, cardinality, expansionFactor) for _ in range(numOfBlocks)]

    def call(self, inputs, dem_feature, skip_feature=None, training=None):
        x = inputs
        if hasattr(self, "transitionLayer"):
            x = self.transitionLayer(x, training=training)

        features = [x, dem_feature]
        if skip_feature is not None:
            features.append(skip_feature)

        x = self.concat(features)
        x = self.fuse(x, training=training)

        for layer in self.layers:
            x = layer(x, training=training)

        return x

class Generator(Model):
    def __init__(self, widthPerStage, cardinalityPerStage,
            blocksPerStage, expansionFactor, kernelSize=3,
            resamplingFilter=[1, 2, 1], **kwargs):
        super(Generator, self).__init__(**kwargs)

        self.demEncoder = ConditionEncoder(widthPerStage,
                                           resamplingFilter=resamplingFilter)

        mainLayers = [GeneratorStage(widthPerStage[0], kernelSize, cardinalityPerStage[0], blocksPerStage[0], expansionFactor)]
        mainLayers += [GeneratorStage(widthPerStage[i], kernelSize, cardinalityPerStage[i], blocksPerStage[i],
                            expansionFactor, resamplingFilter) for i in range(1, len(widthPerStage))]
        self.mainLayers = mainLayers

        self.aggregationLayer = BasicConv(filters=1, kernel_size=1, strides=1, padding="same",
                            lrelu=False, use_bias=False, use_bn=False, kernel_initializer="he_normal")

    def call(self, inputs, training=None):
        x = inputs[0]
        dem = inputs[1]

        dem_feats = self.demEncoder(dem, training=training)
        for i in range(len(self.mainLayers)):
            x = self.mainLayers[i](x, dem_feats[-(i+1)], training=training)

        x = self.aggregationLayer(x, training=training)

        return x

class SpatialUNetGenerator(Model):
    def __init__(self, widthPerStage, cardinalityPerStage,
                 blocksPerStage, expansionFactor, kernelSize=3,
                 resamplingFilter=[1, 2, 1], **kwargs):
        super().__init__(**kwargs)

        self.joint_concat = Concatenate(axis=-1)

        self.jointEncoder = ConditionEncoder(widthPerStage,
                                           resamplingFilter=resamplingFilter)

        self.demEncoder = ConditionEncoder(widthPerStage,
                                           resamplingFilter=resamplingFilter)

        self.mainLayers = [
            SpatialUNetGeneratorStage(
                widthPerStage[0], kernelSize, cardinalityPerStage[0],
                blocksPerStage[0], expansionFactor, resamplingFilter=None
            )
        ]

        self.mainLayers += [
            SpatialUNetGeneratorStage(
                widthPerStage[i], kernelSize, cardinalityPerStage[i],
                blocksPerStage[i], expansionFactor,
                resamplingFilter=resamplingFilter
            )
            for i in range(1, len(widthPerStage))
        ]

        self.aggregationLayer = BasicConv(
            filters=1, kernel_size=1, strides=1, padding="same",
            lrelu=False, use_bias=False, use_bn=False,
            kernel_initializer="he_normal"
        )

    def call(self, inputs, training=None):
        z_2d = inputs[0]
        dem = inputs[1]

        joint = self.joint_concat([dem, z_2d])

        joint_feats = self.jointEncoder(joint, training=training)
        dem_feats = self.demEncoder(dem, training=training)

        x = joint_feats[-1]

        for i, layer in enumerate(self.mainLayers):
            level = -(i+1)
            skip = None if i==0 else joint_feats[level]
            x = layer(x,
                      dem_feature=dem_feats[level],
                      skip_feature=skip,
                      training=training)

        return self.aggregationLayer(x, training=training)

def build_generator(
    image_shape=(128, 128, 1),
    latent_dim=128,
    noise_shape=None,
    generator_type="unet",
    widthPerStage=(64, 96, 128, 128, 256, 256),
    cardinalityPerStage=(4, 4, 4, 2, 1, 1),
    blocksPerStage=(2, 2, 2, 2, 1, 1),
    expansionFactor=2,
    kernelSize=3,
    resamplingFilter=[1, 2, 1],
    name="generator",
    intensity_reference_cm=INTENSITY_REFERENCE_CM):

    dem = Input(shape=image_shape, name="dem")
    intensity = Input(shape=(1,), name="noise_std_cm")

    if generator_type.lower() == "unet":
        if noise_shape is None:
            noise_shape = image_shape

        z = Input(shape=noise_shape, name="z_2d")
        generator_core = SpatialUNetGenerator(
            widthPerStage=widthPerStage,
            cardinalityPerStage=cardinalityPerStage,
            blocksPerStage=blocksPerStage,
            expansionFactor=expansionFactor,
            kernelSize=kernelSize,
            resamplingFilter=resamplingFilter)
    elif generator_type.lower() == "r3":
        z = Input(shape=(latent_dim,), name="latent_z")
        generator_core = Generator(
            widthPerStage=widthPerStage,
            cardinalityPerStage=cardinalityPerStage,
            blocksPerStage=blocksPerStage,
            expansionFactor=expansionFactor,
            kernelSize=kernelSize,
            resamplingFilter=resamplingFilter,
        )

    scaled_z = IntensityScaledLatent(
        reference_cm=intensity_reference_cm, name="intensity_scaled_latent"
    )([z, intensity])
    output = generator_core([scaled_z, dem])

    return Model([z, dem, intensity], output, name=name)

