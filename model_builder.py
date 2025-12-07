"""
Model building module with support for different architectures
"""

from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPool2D, BatchNormalization
from keras.applications import MobileNet, VGG16
from keras.layers import GlobalAveragePooling2D


class ModelBuilder:
    def __init__(self, config):
        self.config = config
        
    def build_custom_cnn(self):
        """Build a custom CNN model"""
        model = Sequential()
        
        # Add convolutional layers
        for i, layer_config in enumerate(self.config.CONV_LAYERS):
            if i == 0:
                model.add(Conv2D(
                    layer_config['filters'],
                    layer_config['kernel_size'],
                    activation=layer_config['activation'],
                    input_shape=(
                        self.config.IMAGE_SIZE,
                        self.config.IMAGE_SIZE,
                        self.config.IMAGE_CHANNELS
                    )
                ))
            else:
                model.add(Conv2D(
                    layer_config['filters'],
                    layer_config['kernel_size'],
                    activation=layer_config['activation']
                ))
            
            model.add(MaxPool2D(pool_size=(2, 2)))
            model.add(Dropout(self.config.DROPOUT_RATE))
        
        # Flatten and dense layers
        model.add(Flatten())
        model.add(Dense(self.config.DENSE_UNITS, activation='relu'))
        model.add(Dense(self.config.NUM_CLASSES, activation='softmax'))
        
        return model
    
    def build_mobilenet(self):
        """Build model with MobileNet base"""
        base_model = MobileNet(
            input_shape=(
                self.config.IMAGE_SIZE,
                self.config.IMAGE_SIZE,
                self.config.IMAGE_CHANNELS
            ),
            include_top=False,
            weights='imagenet'
        )
        
        base_model.trainable = False  # Freeze base model
        
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(self.config.NUM_CLASSES, activation='softmax')
        ])
        
        return model
    
    def build_vgg16(self):
        """Build model with VGG16 base"""
        base_model = VGG16(
            input_shape=(
                self.config.IMAGE_SIZE,
                self.config.IMAGE_SIZE,
                self.config.IMAGE_CHANNELS
            ),
            include_top=False,
            weights='imagenet'
        )
        
        base_model.trainable = False  # Freeze base model
        
        model = Sequential([
            base_model,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(self.config.NUM_CLASSES, activation='softmax')
        ])
        
        return model
    
    def build_model(self):
        """Build model based on configuration"""
        if self.config.MODEL_TYPE == 'custom_cnn':
            model = self.build_custom_cnn()
        elif self.config.MODEL_TYPE == 'mobilenet':
            model = self.build_mobilenet()
        elif self.config.MODEL_TYPE == 'vgg16':
            model = self.build_vgg16()
        else:
            raise ValueError(f"Unknown model type: {self.config.MODEL_TYPE}")
        
        # Compile model
        model.compile(
            loss='categorical_crossentropy',
            optimizer=self.config.OPTIMIZER,
            metrics=['acc']
        )
        
        model.summary()
        return model