import torch
import torch.nn.functional as F

from openset_ids.models import (
    VAE,
    StudentHead,
    TeacherHead,
    count_parameters,
    distillation_loss,
    kl_loss,
)


def linear_shapes(module):
    return [(m.in_features, m.out_features) for m in module if isinstance(m, torch.nn.Linear)]


def test_architecture_matches_the_paper():
    teacher, student = TeacherHead(16, [128] * 4, 6), StudentHead(16, 128, 7)
    assert linear_shapes(teacher) == [(16, 128), *[(128, 128)] * 3, (128, 6)]
    assert linear_shapes(student) == [(16, 128), (128, 7), (7, 7)]
    assert count_parameters(student) < 0.1 * count_parameters(teacher)
    student.init_from(teacher)
    assert torch.equal(student[0].weight, teacher[0].weight)


def test_kl_agrees_with_torch_distributions():
    mu, logvar = torch.randn(8, 4), torch.randn(8, 4)
    q = torch.distributions.Normal(mu, (0.5 * logvar).exp())
    p = torch.distributions.Normal(0.0, 1.0)
    expected = torch.distributions.kl_divergence(q, p).sum(1).mean()
    assert torch.isclose(kl_loss(mu, logvar), expected, atol=1e-5)


def test_distillation_loss_limits():
    student, teacher = torch.randn(10, 4), torch.randn(10, 3)
    y = torch.tensor([0, 1, 2, 3, 3, 0, 1, 2, 3, 0])
    hard = distillation_loss(student, teacher, y, 2.0, 0.0)
    assert torch.isclose(hard, F.cross_entropy(student, y))
    # New-class samples (label 3) have no valid teacher answer and must not affect the soft loss.
    soft = distillation_loss(student, teacher, y, 2.0, 1.0)
    changed = teacher.clone()
    changed[y == 3] += 100 * torch.randn(3)
    assert torch.isclose(soft, distillation_loss(student, changed, y, 2.0, 1.0))


def test_conditional_vae_shapes():
    vae = VAE(10, [64, 32], 16, cond_dim=3)
    mu, _ = vae.encode(torch.randn(5, 10))
    assert vae.decode(mu, torch.eye(3)[[0, 1, 2, 0, 1]]).shape == (5, 10)


def test_student_bottleneck_keeps_learning():
    """Regression: with ReLU the n-unit layer died on some seeds and classes were merged."""
    from openset_ids.config import TrainConfig
    from openset_ids.training import seed_everything, train_classifier

    y = torch.arange(600) % 4
    for seed in range(6):
        seed_everything(seed)
        X = 3 * torch.eye(16)[y] + 0.1 * torch.randn(600, 16)
        net = train_classifier(StudentHead(16, 128, 4), X, y, TrainConfig(120, 128, 1e-3, 0.0))
        assert (net(X).argmax(1) == y).float().mean() > 0.95
