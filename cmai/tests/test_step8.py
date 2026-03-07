import os
import sys

import numpy as np

# Add root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cmai.pipelines.training_pipeline import (
    BayesianConfidence,
    ContrastiveLearner,
    LinearKnowledgeRegressor,
    LocalTransformerBlock,
    MCTSRasoner,
    OnlineKMeansClustering,
    QLearningOrchestrator,
    SelfSupervisedLabeler,
    SemanticGNN,
    SGDWeightOptimizer,
)


def test_decagon_algorithms() -> None:
    # 1. k-Means
    kmeans = OnlineKMeansClustering(n_clusters=2)
    data = np.random.rand(10, 8)
    kmeans.partial_fit(data)
    labels = kmeans.predict(data)
    assert len(labels) == 10

    # 2. SGD
    sgd = SGDWeightOptimizer()
    sgd.update(np.random.rand(5, 3), np.random.rand(5))
    assert sgd.initialized

    # 3. RL
    rl = QLearningOrchestrator()
    action = rl.select_action(0)
    rl.update(0, action, 1.0, 1)
    assert rl.q_table[0][action] > 0

    # 4. Regression
    reg = LinearKnowledgeRegressor()
    reg.fit([[1], [2]], [2, 4])
    assert reg.model.predict([[3]])[0] > 5

    # 5. Bayesian
    bayesian = BayesianConfidence()
    # Dummy fit and predict
    X = np.random.rand(10, 2)
    y = np.random.rand(10)
    bayesian.model.fit(X, y)
    mu, _std = bayesian.estimate_confidence(X[:1])
    assert mu is not None

    # 6. MCTS
    mcts = MCTSRasoner()
    assert mcts.search("state") == "Optimal Path Found"

    # 7. Contrastive
    cl = ContrastiveLearner()
    assert cl.refine("a", "b", "c") == "a"

    # 8. Self-supervised
    ssl = SelfSupervisedLabeler()
    assert "auto-label" in ssl.label_document("text")

    # 9. GNN
    gnn = SemanticGNN()
    assert gnn.navigate("node") == []

    # 10. Transformer
    transformer = LocalTransformerBlock()
    seq = np.random.rand(5, 5)
    assert np.array_equal(transformer.attend(seq), seq)


if __name__ == "__main__":
    test_decagon_algorithms()
