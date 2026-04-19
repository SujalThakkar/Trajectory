import numpy as np

class RSVD:
    def __init__(self, n_factors=10, n_epochs=100, lr=0.01, reg=0.1):
        """
        Regularized Singular Value Decomposition (RSVD) using Gradient Descent.
        
        Parameters:
        n_factors (int): Number of latent factors.
        n_epochs (int): Number of training iterations.
        lr (float): Learning rate.
        reg (float): Regularization parameter (lambda).
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.U = None
        self.V = None
        self.history = []

    def fit(self, X):
        """
        Train the RSVD model on matrix X.
        X: 2D numpy array (n_students, n_outcomes)
        """
        n_users, n_items = X.shape
        
        # Initialize latent matrices with very small random values
        self.U = np.random.normal(scale=0.01, size=(n_users, self.n_factors))
        self.V = np.random.normal(scale=0.01, size=(n_items, self.n_factors))
        
        # Gradient Descent
        for epoch in range(self.n_epochs):
            total_loss = 0
            count = 0
            
            # Predict the entire matrix
            predictions = np.dot(self.U, self.V.T)
            
            # Iterate over all elements (assuming dense for this specific project implementation)
            # In real RSVD for recommenders, we only iterate over non-zero values.
            # Here, we treat the student-outcome matrix as mostly complete for training.
            for i in range(n_users):
                for j in range(n_items):
                    if not np.isnan(X[i, j]):
                        error = X[i, j] - predictions[i, j]
                        
                        # Update U and V
                        u_temp = self.U[i, :].copy()
                        self.U[i, :] += self.lr * (error * self.V[j, :] - self.reg * self.U[i, :])
                        self.V[j, :] += self.lr * (error * u_temp - self.reg * self.V[j, :])
                        
                        total_loss += error**2
                        count += 1
            
            # Add regularization to loss
            total_loss += (self.reg / 2.0) * (np.sum(self.U**2) + np.sum(self.V**2))
            mse = total_loss / count if count > 0 else 0
            self.history.append(mse)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{self.n_epochs} - Loss: {mse:.4f}")
                
        return self

    def predict(self, user_idx=None):
        """
        Predict the entire matrix or for a specific user.
        """
        full_pred = np.dot(self.U, self.V.T)
        if user_idx is not None:
            return full_pred[user_idx, :]
        return full_pred

    def get_latent_features(self):
        return self.U, self.V
