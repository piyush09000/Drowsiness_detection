import tensorflow as tf
from tensorflow.keras import layers, Model

# ---------- Residual TCN Block ----------
def tcn_block(x, filters, dilation, dropout=0.2):
    shortcut = x

    y = layers.ZeroPadding1D((2*dilation,0))(x)
    y = layers.Conv1D(
        filters,
        3,
        dilation_rate=dilation,
        padding="valid",
        kernel_initializer="he_normal"
    )(y)

    y = layers.LayerNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.SpatialDropout1D(dropout)(y)

    y = layers.ZeroPadding1D((2*dilation,0))(y)
    y = layers.Conv1D(
        filters,
        3,
        dilation_rate=dilation,
        padding="valid"
    )(y)

    y = layers.LayerNormalization()(y)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters,1)(shortcut)

    x = layers.Add()([shortcut,y])
    x = layers.Activation("relu")(x)
    return x


# ---------- Lightweight Temporal Attention ----------
def temporal_attention(x):
    score = layers.Dense(1, activation="tanh")(x)
    weights = layers.Softmax(axis=1)(score)
    x = layers.Multiply()([x,weights])
    return x


# ---------- Model ----------
def build_tcn_attention_model(
    sequence_length=30,
    feature_dim=8,
):

    inputs = layers.Input(
        shape=(sequence_length,feature_dim),
        name="sequence_input"
    )

    x = inputs

    # lighter but strong TCN stack
    for d in [1,2,4,8]:
        x = tcn_block(
            x,
            filters=32,
            dilation=d,
            dropout=0.2
        )

    # TFLite-safe attention
    x = temporal_attention(x)

    x = layers.GlobalAveragePooling1D()(x)

    # Dense head
    x = layers.Dense(
        64,
        activation="relu"
    )(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(
        32,
        activation="relu"
    )(x)

    # multitask outputs
    drowsy = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    eye = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    yawn = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    outputs = layers.Concatenate(name="output")(
        [drowsy,eye,yawn]
    )

    return Model(
        inputs,
        outputs,
        name="DrowseGuard_Pi_Optimized"
    )


if __name__=="__main__":
    model=build_tcn_attention_model()
    model.summary()