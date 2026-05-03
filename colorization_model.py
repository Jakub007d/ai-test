import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import Tuple

class ColorizationModel:
    def __init__(self, input_dim: int = 12):
        """
        Initialize the colorization model.
        
        Args:
            input_dim: Dimension of input features (9 neighborhood + 1 center + 2 position)
        """
        self.input_dim = input_dim
        self.model = self._build_model()
    
    def _build_model(self) -> keras.Model:
        """Build the neural network model for color prediction."""
        model = keras.Sequential([
            layers.Dense(256, activation='relu', input_shape=(self.input_dim,)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            
            layers.Dense(3, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 1024, verbose: int = 1) -> keras.callbacks.History:
        """
        Train the colorization model.
        
        Args:
            X_train: Training input data
            y_train: Training target data
            X_val: Validation input data
            y_val: Validation target data
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity level
        
        Returns:
            Training history
        """
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return history
    
    def predict_colors(self, X: np.ndarray) -> np.ndarray:
        """
        Predict RGB colors for given input features.
        
        Args:
            X: Input features
        
        Returns:
            Predicted RGB values
        """
        return self.model.predict(X)
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Load a pre-trained model."""
        self.model = keras.models.load_model(filepath)

class ConvolutionalColorizationModel:
    """Alternative CNN-based model for better spatial understanding."""
    
    def __init__(self, input_shape: Tuple[int, int] = (256, 256)):
        """
        Initialize the CNN-based colorization model.
        
        Args:
            input_shape: Shape of input grayscale images (height, width)
        """
        self.input_shape = input_shape
        self.model = self._build_cnn_model()
    
    def _build_cnn_model(self) -> keras.Model:
        """Build a CNN model for image colorization."""
        input_layer = layers.Input(shape=(*self.input_shape, 1))
        
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        output = layers.Conv2D(3, 3, padding='same', activation='sigmoid')(x)
        
        model = keras.Model(inputs=input_layer, outputs=output)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def prepare_cnn_data(self, gray_images: np.ndarray, rgb_images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for CNN training."""
        X = np.expand_dims(gray_images, axis=-1)
        y = rgb_images
        return X, y
    
    def train(self, gray_images: np.ndarray, rgb_images: np.ndarray, 
              epochs: int = 100, batch_size: int = 8, validation_split: float = 0.2) -> keras.callbacks.History:
        """Train the CNN model."""
        X, y = self.prepare_cnn_data(gray_images, rgb_images)
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7
            )
        ]
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def colorize_image(self, gray_image: np.ndarray) -> np.ndarray:
        """Colorize a single grayscale image."""
        if len(gray_image.shape) == 2:
            gray_input = np.expand_dims(np.expand_dims(gray_image, axis=-1), axis=0)
        else:
            gray_input = np.expand_dims(gray_image, axis=0)
        
        colored_output = self.model.predict(gray_input)
        return colored_output[0]
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Load a pre-trained model."""
        self.model = keras.models.load_model(filepath)