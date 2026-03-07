import numpy as np
import torch

from cmai.pipelines.training_pipeline import (
    LinearKnowledgeRegressor,
    OnlineKMeansClustering,
    QLearningOrchestrator,
    SGDWeightOptimizer,
)


def test_kmeans_shapes():
    """Ensure OnlineKMeansClustering handles tensor shapes correctly."""
    N, D, K = 10, 1536, 5
    kmeans = OnlineKMeansClustering(n_clusters=K, embedding_dim=D)
    data = torch.randn(N, D)
    
    kmeans.partial_fit(data)
    preds = kmeans.predict(data)
    
    assert preds.shape == (N,)
    assert kmeans.centroids.shape == (K, D)

def test_sgd_optimizer_shapes():
    """Ensure SGDWeightOptimizer handles input/output shapes correctly."""
    N, D = 8, 1536
    sgd = SGDWeightOptimizer(input_dim=D)
    X = torch.randn(N, D)
    y = torch.randn(N, 1)
    
    sgd.update(X, y)
    assert sgd.weights.shape == (D, 1)

def test_qlearning_shapes():
    """Ensure QLearningOrchestrator handles table state shapes correctly."""
    S, A = 10, 3
    q = QLearningOrchestrator(n_states=S, n_actions=A)
    assert q.q_table.shape == (S, A)
    
    action = q.select_action(0)
    assert isinstance(action, int)
    assert 0 <= action < A

def test_regression_shapes():
    """Ensure LinearKnowledgeRegressor interface works."""
    reg = LinearKnowledgeRegressor()
    X = np.random.randn(5, 2)
    y = np.random.randn(5)
    reg.fit(X, y)
    # Simple check that it doesn't crash

def test_sgd_overfit_single_batch():
    """STRESS TEST: Ensure SGDWeightOptimizer can overfit a single tiny batch to zero loss."""
    D = 128
    sgd = SGDWeightOptimizer(input_dim=D)
    # Target: y = X * random_target_weights
    target_weights = torch.randn(D, 1).to(sgd.device)
    X = torch.randn(10, D).to(sgd.device)
    y = X @ target_weights
    
    # Train for many iterations on the SAME batch
    initial_loss = torch.nn.functional.mse_loss(X @ sgd.weights, y).item()
    
    for _ in range(200):
        sgd.update(X, y)
        
    final_loss = torch.nn.functional.mse_loss(X @ sgd.weights, y).item()
    
    print(f"Initial Loss: {initial_loss:.6f} -> Final Loss: {final_loss:.6f}")
    assert final_loss < 0.01 or final_loss < initial_loss * 0.01, f"Optimizer failed to overfit. Loss: {final_loss}"
