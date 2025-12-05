import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from models.base_model import BaseModel


class NeuralNetworkModel(BaseModel):
    """Neural Network with multiple hidden layers"""
    
    def __init__(self, config):
        super().__init__("Neural Network")
        self.config = config
        self.history = None
        
    def build(self, input_dim):
        """
        Build Neural Network architecture
        
        Args:
            input_dim: Number of input features
        """
        self.model = keras.Sequential([
            layers.Dense(
                self.config.NN_LAYER_SIZES[0], 
                activation='relu', 
                input_shape=(input_dim,)
            ),
            layers.Dropout(self.config.NN_DROPOUT),
            
            layers.Dense(self.config.NN_LAYER_SIZES[1], activation='relu'),
            layers.Dropout(self.config.NN_DROPOUT),
            
            layers.Dense(self.config.NN_LAYER_SIZES[2], activation='relu'),
            layers.Dropout(self.config.NN_DROPOUT),
            
            layers.Dense(self.config.NN_LAYER_SIZES[3], activation='relu'),
            
            layers.Dense(1)
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.config.NN_LEARNING_RATE
            ),
            loss='mse',
            metrics=['mae']
        )
        
        print(f"{self.name}: Model built")
        print(f"  Architecture: {' -> '.join(map(str, self.config.NN_LAYER_SIZES))} -> 1")
        
    def train(self, X_train, y_train, X_val, y_val):
        """
        Train Neural Network
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
        """
        if self.model is None:
            self.build(X_train.shape[1])
        
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.config.NN_PATIENCE,
            restore_best_weights=True
        )
        
        print(f"Training {self.name}...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config.NN_EPOCHS,
            batch_size=self.config.NN_BATCH_SIZE,
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.is_trained = True
        
        print(f"{self.name} training completed")
        print(f"  Epochs trained: {len(self.history.history['loss'])}")
        print(f"  Final training loss: {self.history.history['loss'][-1]:.4f}")
        print(f"  Final validation loss: {self.history.history['val_loss'][-1]:.4f}")
        
        return self.model
    
    def get_history(self):
        """Return training history"""
        return self.history