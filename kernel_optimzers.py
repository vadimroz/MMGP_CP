import gpytorch
import numpy as np
import torch
from gpytorch.constraints import GreaterThan, Positive

NUM_LABELS = 225

class ComplexRBF(gpytorch.kernels.Kernel):
    is_stationary = True

    def __init__(self, lengthscale_init, manifolds=5, labeled_samples=NUM_LABELS, **kwargs):
        super(ComplexRBF, self).__init__(**kwargs)
        self.num_manifolds = manifolds
        self.labeled_samples = labeled_samples

        self.register_parameter(name="raw_lengthscale", parameter=torch.nn.Parameter(torch.tensor(lengthscale_init)))
        self.register_constraint("raw_lengthscale", gpytorch.constraints.Positive())

    @property
    def lengthscale(self):
        return self.raw_lengthscale_constraint.transform(self.raw_lengthscale)

    def forward(self, x1, x2=None, **kwargs):
        if x2 is None:
            x2 = x1
        dist = calc_euclidean_distance(x1, x2)
        K = torch.exp(-dist.pow(2)/self.lengthscale.pow(2))

        return K


class MMGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, labeled_samples=NUM_LABELS):
        super(MMGPModel, self).__init__(train_x, train_y, likelihood)
        self.output_shape = train_y.size(0)
        self.train_y = train_y
        self.learnable_mean = torch.nn.Parameter(torch.zeros(1))
        self.manifolds = train_x.size(-1)
        self.labeled_samples = torch.tensor(labeled_samples)

        lengthscale_init = np.ones(self.manifolds)*5.
        self.kernels = torch.nn.ModuleList([ComplexRBF(lengthscale_init[i]) for i in range(self.manifolds)])

        self.mean_module = gpytorch.means.ConstantMean()
        self.mvn = None

    def forward(self, x, **kwargs):
        desired_output_shape = kwargs.pop('output_shape', self.labeled_samples)
        normalize_covariance_matrix = kwargs.pop('normalize', True)

        cov_matrix = torch.zeros((x.shape[1], x.shape[1]))
        cov_matrix = cov_matrix.contiguous()

        x = x.permute(2, 1, 0)

        K = [self.kernels[i](x[i], x[i]) for i in range(self.manifolds)]
        for i in range(self.manifolds):
            for j in range(self.manifolds):
                cov_matrix = cov_matrix + K[i] @ K[j].T

        if normalize_covariance_matrix:
            diag = cov_matrix.diagonal(dim1=-2, dim2=-1)
            norm_factor = torch.sqrt(diag.unsqueeze(1) * diag.unsqueeze(0))
            cov_matrix = cov_matrix / norm_factor

        cov_matrix = cov_matrix[:desired_output_shape, :desired_output_shape]

        mean = torch.zeros(cov_matrix.shape[0])
        mvn = gpytorch.distributions.MultivariateNormal(mean, cov_matrix)

        return mvn


def calc_euclidean_distance(x1, x2):
    adjustment = x1.mean(-2, keepdim=True)
    x1 = x1 - adjustment
    x2 = x2 - adjustment
    x1_real = x1.real
    x1_imag = x1.imag
    x2_real = x2.real
    x2_imag = x2.imag

    # Compute squared norms for real and imaginary parts
    x1_real_squared_norm = (x1_real ** 2).sum(dim=1).view(-1, 1)
    x1_imag_squared_norm = (x1_imag ** 2).sum(dim=1).view(-1, 1)
    x2_real_squared_norm = (x2_real ** 2).sum(dim=1).view(1, -1)
    x2_imag_squared_norm = (x2_imag ** 2).sum(dim=1).view(1, -1)

    # Compute the matrix multiplication terms
    cross_term_real = torch.matmul(x1_real, x2_real.T)
    cross_term_imag = torch.matmul(x1_imag, x2_imag.T)

    # Combine the squared norms and cross terms
    dist_real = x1_real_squared_norm + x2_real_squared_norm - 2 * cross_term_real
    dist_imag = x1_imag_squared_norm + x2_imag_squared_norm - 2 * cross_term_imag

    # Clamp to zero to avoid small negative numbers due to numerical errors
    mask = dist_real < 1e-5
    dist_real[mask] = 0
    mask = dist_real < 1e-5
    dist_imag[mask] = 0

    # Sum the real and imaginary parts to get the final squared distance
    dist = (dist_real + dist_imag).pow(0.5)

    return dist


def train_gp_model(x, y, verbose=True, epochs=45, labeled_samples=NUM_LABELS):

    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.complex128)
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=torch.float32)

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise_covar.register_constraint("raw_noise", Positive())
    likelihood.noise = 1

    model = MMGPModel(train_x=x, train_y=y, likelihood=likelihood, labeled_samples=labeled_samples)
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    training_iter = epochs
    with gpytorch.settings.lazily_evaluate_kernels(False):
        for i in range(training_iter):
            optimizer.zero_grad()
            output = model(x)
            loss = -mll(output, y)
            noise = model.likelihood.noise.item()
            loss.backward()
            if i % 10 == 0 and verbose:
                epsilons = ", ".join(f"{ls:.3f}" for ls in [kernel.lengthscale.item() for kernel in model.kernels])
                noise = model.likelihood.noise.item()
                print(f'Iter {i + 1}/{training_iter} - '
                      f'Loss: {loss.item():.3f} - '
                      f'Noise: {noise:.7f} - '
                      f'Epsilons: {epsilons} - '
                      )

            optimizer.step()
        model.eval()
        likelihood.eval()

    # checkpoint = {
    #     'model_state_dict': model.state_dict(),
    #     'likelihood_state_dict': likelihood.state_dict(),
    #     'optimizer_state_dict': optimizer.state_dict(),
    #     'epochs': training_iter,
    # }
    # torch.save(checkpoint, f'GRP_CP/checkpoints/model_15_db_300_ms.pth')

    return model, likelihood, None, noise
