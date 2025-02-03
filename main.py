import os

import scipy
from rir_generator import generate
from tqdm import tqdm

from helper_functions import *
from kernel_optimzers import *

verbose = 0
estimator = Estimator.GPR_CP
sets = 10
gamma = 32
noise_user = None
kernel_type = KernelType.ComplexRBF
axis = Axis.X
snr = 5
reverb = 0.3
biased = 'biased'
z_scores = [1.645, 1.96, 2.576]

gamma = gamma if estimator == Estimator.GPR_CP else 'N/A'
c = 340  # Sound velocity in meters / second
LL = [5.2, 6.2, 3.5]  # Room dimensions in meters

fs = 16000  # Sampling frequency
Ps = 3 * fs  # Signal length for unlabelled samples and test samples
Pl = 3 * fs
d = 0.2  # Distance between microphones

confs = 1. - torch.Tensor([0.1, 0.05, 0.01])

# See Fig.3 in paper
rp = np.array([[0.5, 3 - d / 2, 1.5], [0.5, 3 + d / 2, 1.5],
               [1.5 - d / 2, 0.5, 1.5], [1.5 + d / 2, 0.5, 1.5],
               [3.5 - d / 2, 0.5, 1.5], [3.5 + d / 2, 0.5, 1.5],
               [1.5 - d / 2, 5.7, 1.5], [1.5 + d / 2, 5.7, 1.5],
               [3.5 - d / 2, 5.7, 1.5], [3.5 + d / 2, 5.7, 1.5]])

Mics = rp.shape[0]  # No. of mics
MANIFOLDS = Mics // 2  # No. of pairs

start_x = 2.7
start_y = 2
start_z = 1.5  # Starting point of region of interest

stop_x = 4.7
stop_y = 4
stop_z = 1.5  # End point of region of interest

# params for Welch Periodogram computation
NFFT = 2 ** 11  # No. of frequency bins
len_win = 2 ** 11  # Window length
noverlap = round(len_win * 0.75)

# See detailed description at "Simulation Results: Section
lx = ly = 15  # labeled samples grid
LABELED_SAMPLES = lx * ly  # No. of labeled samples
UNLABELED_SAMPLES = 100  # No. of unlabeled samples
TOTAL_TRAIN_SAMPLES = LABELED_SAMPLES + UNLABELED_SAMPLES  # No. of training samples
TEST_SAMPLES = 200  # No. of test samples

left_range, right_range = gen_rl_rb(snr, reverb)

labelled = np.arange(LABELED_SAMPLES)
x_pos_labelled = np.linspace(start_x, stop_x, lx)
y_pos_labelled = np.linspace(start_y, stop_y, ly)
yl, xl = np.meshgrid(y_pos_labelled, x_pos_labelled)
root_path = f'GRP_CP/final_rtfs/{int(reverb * 1000)}_rvrb/test_{snr}_db'

print(f'{root_path}')

# Load the compressed .npz file which created by create_data.py
data = np.load(f'/{root_path}/audio_samples_train_labeled_{LABELED_SAMPLES}_train_unlabeled_{UNLABELED_SAMPLES}_test_{TEST_SAMPLES}.npz')

X = xl.flatten()
Y = yl.flatten()

# Access the unlabeled and test audio samples
unlabeled_audio_samples = data['unlabelled']
labeled_audio_samples = data['labeled']
test_audio_samples = data['test']
unlabeled_audio_samples = np.int16(unlabeled_audio_samples / np.max(np.abs(unlabeled_audio_samples)) * 32767)
test_audio_samples = np.int16(test_audio_samples / np.max(np.abs(test_audio_samples)) * 32767)
labeled_audio_samples = np.int16(labeled_audio_samples / np.max(np.abs(labeled_audio_samples)) * 32767)

print(f'estimator= {estimator.name}, SNR={snr}, gamma={gamma}, Axis={axis}')

crit_values = [0.1, 0.05, 0.01]
success = [0] * len(crit_values)
PI_width_GPR_CP = [0] * len(crit_values)
PI_width_GPR = [0] * len(crit_values)

for set_ in range(sets):

    # Generate unlabelled random set positions
    x_unlabelled = start_x + (stop_x - start_x) * np.random.rand(UNLABELED_SAMPLES)
    y_unlabelled = start_y + (stop_y - start_y) * np.random.rand(UNLABELED_SAMPLES)

    # All training positions
    train_labels_px = np.concatenate([X, x_unlabelled])
    train_labels_py = np.concatenate([Y, y_unlabelled])

    # Generate test positions
    test_label_px = start_x + (stop_x - start_x) * np.random.rand(TEST_SAMPLES)
    test_label_py = start_y + (stop_y - start_y) * np.random.rand(TEST_SAMPLES)

    F = np.arange(10, 301)  # selected frequency bins for creating feature vector corresponding to 100-2400Hz
    beta = reverb
    nsample = int(beta * fs * 0.8)

    # Generate RIRs
    h_file = f'GRP_CP/{root_path}/h_seed_123456789_{int(beta * 1000)}ms_n_{TOTAL_TRAIN_SAMPLES}_q_{TEST_SAMPLES}_set_{set_}.npz'

    if os.path.exists(h_file):
        h = np.load(h_file)
        h_reverb_train = h['training']
        h_reverb_test = h['test']
        test_label_px, test_label_py, train_labels_px, train_labels_py = h['px'], h['py'], h['pos_x'], h['pos_y']
        print(f'Loaded {h_file}\n')
    else:
        print(f'The file {h_file} does not exist. Creating it.\n')
        h_reverb_train = np.zeros((nsample, Mics, TOTAL_TRAIN_SAMPLES))
        for i in tqdm(range(TOTAL_TRAIN_SAMPLES)):
            curr_pos = [train_labels_px[i], train_labels_py[i], start_z]
            h_reverb_train[:, :, i] = generate(c=c,
                                               fs=fs,
                                               r=rp,
                                               s=curr_pos,
                                               L=LL,
                                               nsample=nsample,
                                               reverberation_time=beta)

        h_reverb_test = np.zeros((nsample, Mics, TEST_SAMPLES))
        for i in tqdm(range(TEST_SAMPLES)):
            curr_pos = [test_label_px[i], test_label_py[i], start_z]
            h_reverb_test[:, :, i] = generate(c=c,
                                              fs=fs,
                                              r=rp,
                                              s=curr_pos,
                                              L=LL,
                                              nsample=nsample,
                                              reverberation_time=beta)

        np.savez_compressed(h_file,
                            training=h_reverb_train,
                            test=h_reverb_test,
                            px=test_label_px,
                            py=test_label_py,
                            pos_x=train_labels_px,
                            pos_y=train_labels_py)

    # Generate training set measurments and estimate RTFs
    speech_signal_unlabelled = unlabeled_audio_samples[:, :Ps]  # source signal (speech) for unlabelled set
    speech_signal_labelled = labeled_audio_samples[:, :Ps]  # source signal (speech) for labelled set
    RTF_train_container = np.zeros((NFFT // 2 + 1, TOTAL_TRAIN_SAMPLES, MANIFOLDS), dtype=np.complex128)
    RTF_train_container_biased = np.zeros((NFFT // 2 + 1, TOTAL_TRAIN_SAMPLES, MANIFOLDS), dtype=np.complex128)
    RTF_train_container_unbiased = np.zeros((NFFT // 2 + 1, TOTAL_TRAIN_SAMPLES, MANIFOLDS), dtype=np.complex128)

    sig = np.hstack([np.transpose(speech_signal_labelled[:LABELED_SAMPLES, :]),
                     np.transpose(speech_signal_unlabelled[:UNLABELED_SAMPLES, :])])

    t = np.zeros((TOTAL_TRAIN_SAMPLES, MANIFOLDS))

    RTF_train_filename = f'GRP_CP/{root_path}/RTF_seed_123456789_{int(beta * 1000)}ms_SNR_{snr}_xsample_{lx}_ysample_{ly}_total_train_{TOTAL_TRAIN_SAMPLES}_set_{set_}.npz_{biased}.npz'
    if not os.path.exists(RTF_train_filename):
        print(f'Start calculating Train RTF for {TOTAL_TRAIN_SAMPLES} training samples\n')
        for i in tqdm(range(TOTAL_TRAIN_SAMPLES)):
            curr_pos = [train_labels_px[i], train_labels_py[i], start_z]
            for m in range(MANIFOLDS):  # M pair of Mics

                # this is an implementation of Eq. (1)
                zs1 = np.convolve(h_reverb_train[:, 2 * m, i], sig[:, i], mode='same')
                zs2 = np.convolve(h_reverb_train[:, 2 * m + 1, i], sig[:, i], mode='same')
                n1 = np.random.randn(len(zs1))
                n2 = np.random.randn(len(zs2))
                Gn1 = np.sqrt(np.var(zs1) / np.var(n1) * 10 ** (-snr / 10))
                Gn2 = np.sqrt(np.var(zs2) / np.var(n2) * 10 ** (-snr / 10))
                z1 = zs1 + Gn1 * n1
                z2 = zs2 + Gn2 * n2
                _, cross_spec21 = scipy.signal.csd(z2,
                                                   z1,
                                                   fs=fs,
                                                   nperseg=len_win,
                                                   noverlap=noverlap)
                _, spec11 = scipy.signal.welch(z1,
                                               fs=fs,
                                               nperseg=len_win,
                                               noverlap=noverlap)
                _, spec_noise = scipy.signal.welch(Gn1 * n1,
                                                   fs=fs,
                                                   nperseg=len_win,
                                                   noverlap=noverlap)

                RTF_train_container_biased[:, i, m] = cross_spec21 / (spec11 + 1e-8)
                RTF_train_container_unbiased[:, i, m] = cross_spec21 / (spec11-spec_noise + 1e-8)

        np.savez_compressed(RTF_train_filename + '_biased', RTF_train_container_biased)
        np.savez_compressed(RTF_train_filename + '_unbiased', RTF_train_container_unbiased)
    else:
        print(f'Loaded {RTF_train_filename}\n')
        RTF_train_container = np.load(RTF_train_filename)['arr_0']

    # extract only 100-2400Hz freqz
    RTF_train_band_F = RTF_train_container[F, :, :]

    RTF_test_container = np.zeros((NFFT // 2 + 1, TEST_SAMPLES, MANIFOLDS), dtype=np.complex128)
    RTF_test_container_biased = np.zeros((NFFT // 2 + 1, TEST_SAMPLES, MANIFOLDS), dtype=np.complex128)
    RTF_test_container_unbiased = np.zeros((NFFT // 2 + 1, TEST_SAMPLES, MANIFOLDS), dtype=np.complex128)

    RTF_test_filename = f'GRP_CP/{root_path}/RTF_seed_123456789_{int(beta * 1000)}ms_SNR_{snr}_xsample_{lx}_ysample_{ly}_total_test_{TEST_SAMPLES}_set_{set_}.npz_{biased}.npz'
    if not os.path.exists(RTF_test_filename):
        print(f'Start calculating Test RTF for {TEST_SAMPLES} test samples ate SNR {snr}\n')
        for i in tqdm(range(TEST_SAMPLES)):
            for m in range(MANIFOLDS):
                sig = test_audio_samples[i, :Ps]
                ys1 = np.convolve(h_reverb_test[:, 2 * m, i], sig, mode='same')
                ys2 = np.convolve(h_reverb_test[:, 2 * m + 1, i], sig, mode='same')
                n1 = np.random.randn(Ps)
                n2 = np.random.randn(Ps)
                Gn1 = np.sqrt(np.var(ys1) / np.var(n1) * 10 ** (-snr / 10))
                Gn2 = np.sqrt(np.var(ys2) / np.var(n2) * 10 ** (-snr / 10))
                y1 = ys1 + Gn1 * n1
                y2 = ys2 + Gn2 * n2

                _, cross_spec21 = scipy.signal.csd(y2,
                                                   y1,
                                                   fs=fs,
                                                   nperseg=len_win,
                                                   noverlap=noverlap)
                _, spec11 = scipy.signal.welch(y1,
                                               fs=fs,
                                               nperseg=len_win,
                                               noverlap=noverlap)
                _, spec_noise = scipy.signal.welch(Gn1 * n1,
                                                   fs=fs,
                                                   nperseg=len_win,
                                                   noverlap=noverlap)
                RTF_test_container_biased[:, i, m] = cross_spec21 / (spec11 + 1e-8)
                RTF_test_container_unbiased[:, i, m] = cross_spec21 / (spec11 - spec_noise + 1e-8)

        np.savez_compressed(RTF_test_filename + '_biased', RTF_test_container_biased)
        np.savez_compressed(RTF_test_filename + '_unbiased', RTF_test_container_unbiased)

    else:
        print(f'Loaded {RTF_test_filename}\n')
        RTF_test_container = np.load(RTF_test_filename)['arr_0']

    RTF_test_container = torch.tensor(RTF_test_container, dtype=torch.complex128)
    RTF_train_band_F = torch.tensor(RTF_train_band_F, dtype=torch.complex128)

    RTF_test_band_F = RTF_test_container[F, :, :]

    if axis == Axis.X:
        train_labels = train_labels_px[labelled]
        test_label = test_label_px
    else:
        train_labels = train_labels_py[labelled]
        test_label = test_label_py

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise_covar.register_constraint("raw_noise", Positive())

    model = MMGPModel(RTF_train_band_F.clone().detach().to(dtype=torch.complex128),
                      torch.tensor(train_labels, dtype=torch.float32),
                      likelihood=likelihood,
                      labeled_samples=lx*ly)

    checkpoint = torch.load(f'GRP_CP/checkpoints/model_{snr}_db_{int(beta * 1000)}_ms.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    likelihood.load_state_dict(checkpoint['likelihood_state_dict'])
    model.eval()
    likelihood.eval()

    # model, likelihood, epsilons, noise = train_gp_model(x=RTF_train_band_F, y=train_labels)

    Amult = torch.cat([torch.Tensor(train_labels), torch.tensor([0])], dim=-1).unsqueeze_(-1)
    Bmult = torch.zeros_like(Amult)
    Bmult[-1] = 1

    test_label_sorted = np.argsort(test_label)
    for test_ in range(TEST_SAMPLES):

        curr_pis_90 = 0.1

        if verbose:
            print(f'Iter: {test_} - Test: {test_label[test_]:.3f}')

        training_test_input = np.insert(RTF_train_band_F, LABELED_SAMPLES, RTF_test_band_F[:, test_, :], axis=1)

        with gpytorch.settings.lazily_evaluate_kernels(False):
            with torch.no_grad():
                mvn = model.forward(training_test_input, **{'output_shape': train_labels.size + 1})
                mvn_GPR_CP = likelihood(mvn)
                L_GPR_CP = mvn_GPR_CP.lazy_covariance_matrix.cholesky(upper=False)
                cov_GPR = mvn.lazy_covariance_matrix

        if estimator == Estimator.GPR_CP:

            pis = prediction_regions_symmetric(L=L_GPR_CP, Amult=Amult,Bmult=Bmult, gamma=gamma,
                                               confs=confs, lb=left_range, rb=right_range)

            for conf_ind, (curr_conf, curr_pis) in enumerate(zip(pis.conf_levels, pis.all_pis)):

                PI_width_GPR_CP[conf_ind] += curr_pis[1] - curr_pis[0]
                success[conf_ind] += curr_pis[0] <= test_label[test_] <= curr_pis[1]

                if verbose:
                    print(f'\t\t\t\tCritical: {curr_conf:.2f}: '
                          f'{estimator.name}: {curr_pis[0] <= test_label[test_] <= curr_pis[1]} - '
                          f'PI width: {(curr_pis[1] - curr_pis[0]):.3f} - '
                          f'PI: [{curr_pis[0]:.3f}, {curr_pis[1]:.3f}] - '
                          )

        elif estimator in [Estimator.GPR, Estimator.JK, Estimator.JKP]:

            dim = train_labels.size + 1
            Kit = cov_GPR[:-1, dim - 1].unsqueeze(1)
            Kii = cov_GPR[:dim - 1, :dim - 1]
            noise_scale = likelihood.noise.item()
            Kii_noisy = Kii + torch.eye(dim-1) * noise_scale
            L_GPR = Kii_noisy.cholesky(upper=False)
            mu = (Kit.T @ L_GPR._cholesky_solve(torch.tensor(train_labels).unsqueeze(-1), upper=False)).item()
            sig2 = (cov_GPR[dim - 1, dim - 1] - Kit.T @ L_GPR._cholesky_solve(Kit, upper=False)).item()

            for curr_conf in range(len(confs)):

                score = z_scores[curr_conf]

                if estimator == Estimator.GPR:
                    curr_pis = portion.closed(max(mu - np.sqrt(sig2)*score, 2.7), min(mu + np.sqrt(sig2)*score, 4.7)) or left_range[curr_conf]

                elif estimator == Estimator.JKP:
                    mu_loo = torch.empty(dim - 1)

                    for sample in range(dim - 1):
                        mask = torch.ones(dim - 1, dtype=torch.bool)
                        mask[sample] = False

                        y_train_loo = torch.tensor(train_labels).unsqueeze(-1)[mask]
                        Kit_loo = Kit[mask]

                        Kii_noisy_dense = Kii_noisy.to_dense()
                        Kii_noisy_masked = Kii_noisy_dense[mask][:, mask]
                        L_JKP = torch.linalg.cholesky(Kii_noisy_masked, upper=False)

                        mu_loo[sample] = (Kit_loo.T @ torch.cholesky_solve(y_train_loo, L_JKP, upper=False)).item()

                    ind_q = (np.ceil(confs[curr_conf] * (train_labels.size + 1))).to(torch.int).item()

                    K_inv_y = L_GPR._cholesky_solve(torch.tensor(train_labels).unsqueeze(-1), upper=False).squeeze_(-1)
                    K_inv = L_GPR._cholesky_solve(torch.eye(train_labels.size).to(dtype=Kii_noisy.dtype), upper=False).diagonal(dim1=-1, dim2=-2)
                    R_loo = torch.abs(K_inv_y / K_inv)

                    left_bound, _ = torch.sort(mu_loo - R_loo, descending=False)
                    right_bound, _ = torch.sort(mu_loo + R_loo, descending=False)

                    q_hat_left = left_bound[-ind_q-1]
                    q_hat_right = right_bound[ind_q]

                    curr_pis = portion.closed(max(q_hat_left, 2.7), min(q_hat_right, 4.7))

                elif estimator == Estimator.JK:
                    ind_q = (np.ceil(confs[curr_conf] * (train_labels.size + 1))).to(torch.int).item()
                    K_inv_y = L_GPR._cholesky_solve(torch.tensor(train_labels).unsqueeze(-1), upper=False).squeeze_(-1)
                    K_inv = L_GPR._cholesky_solve(torch.eye(train_labels.size).to(dtype=Kii_noisy.dtype), upper=False).diagonal(dim1=-1, dim2=-2)
                    R_loo = torch.abs(K_inv_y / K_inv)

                    R_loo_sorted, _ = torch.sort(R_loo, descending=False)
                    q_hat = R_loo_sorted[ind_q-1]
                    q_hat_left = mu - q_hat
                    q_hat_right = mu + q_hat

                    curr_pis = portion.closed(max(q_hat_left, 2.7), min(q_hat_right, 4.7)) or left_range[curr_conf]

                if estimator == Estimator.JK or estimator == Estimator.JKP:
                    if not curr_pis or (curr_pis.upper - curr_pis.lower < curr_pis_90):
                        curr_pis = left_range[curr_conf] if q_hat_left < 2.7 else right_range[curr_conf]
                    if confs[curr_conf] == 0.9:
                        curr_pis_90 = curr_pis.upper - curr_pis.lower

                PI_width_GPR[curr_conf] += curr_pis.upper - curr_pis.lower
                success[curr_conf] += test_label[test_] in curr_pis

                if verbose:
                    print(f'\t\t\t\tCritical: {confs[curr_conf]:.2f}: '
                          f'{estimator.name}: {curr_pis.lower <= test_label[test_] <= curr_pis.upper} - '
                          f'PI width: {(curr_pis.upper - curr_pis.lower):.3f} - '
                          f'PI: [{curr_pis.lower:.3f}, {curr_pis.upper:.3f}] - '
                          )

        else:
            raise Exception(f'Unknown estimator requested {estimator}')

    pi_with_to_print = PI_width_GPR if estimator in [Estimator.GPR, Estimator.JK, Estimator.JKP] else PI_width_GPR_CP
    print(f'[Accumulated stats]'
          f'{estimator.name} '
          f'SNR: {snr}, '
          f'Expected coverage {1 - np.array(crit_values)}. '
          f'{estimator.name} coverage: {np.array(success) / (TEST_SAMPLES * (set_+1)):}, '
          f'{estimator.name} Average PI width: {np.array(pi_with_to_print) / (TEST_SAMPLES * (set_ + 1)):}, '
          f'gamma: {gamma} '
          )
    print('***************')

pass

