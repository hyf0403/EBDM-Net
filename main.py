import os
import torch.utils.data as Data
from Model import Unmixing
import torch.utils
import torch.utils.data
import scipy.io as scio
import time
from tqdm import tqdm
from utility import *
from utilis.eva import result_em
from time import time

seed = 0
os.environ['PYTHONHASHSEED'] = str(seed)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

cases = ['houston', 'JasperRidge']
case = cases[0]

if case == "JasperRidge":
    EPOCH = 1000
    drop_out = 0.1
    learning_rate = 0.03
    step_size = 35
    gamma = 0.7
    weight_decay = 2e-4

if case == "houston":
    EPOCH = 1000
    drop_out = 0.1
    learning_rate = 0.03
    step_size = 35
    gamma = 0.7
    weight_decay = 2e-4

MSE = torch.nn.MSELoss(reduction='mean')

end = []
abu = []
r = []

output_path = 'Results'
method_name = 'EBDM-Net'
mat_folder = output_path + '/' + method_name + '/' + case + '/' + 'mat'
endmember_folder = output_path + '/' + method_name + '/' + case + '/' + 'endmember'
abundance_folder = output_path + '/' + method_name + '/' + case + '/' + 'abundance'
if not os.path.exists(mat_folder):
    os.makedirs(mat_folder)
if not os.path.exists(endmember_folder):
    os.makedirs(endmember_folder)
if not os.path.exists(abundance_folder):
    os.makedirs(abundance_folder)

def train(case, learning_rate=0.01, lam=5e-3, gam=0.04, gam2=9e-5, beta=7e-5):
    # load data
    print(case)
    hsi = load_HSI("dataset/" + case + ".mat")
    data = hsi.array()
    endmember_number = hsi.gt.shape[0]
    line = hsi.rows
    col = hsi.cols
    band_number = data.shape[1]
    batch_size = 1
    num_runs = 1
    stft_result = hsi.stft_result

    for run in range(1, num_runs + 1):

        abundance_GT = torch.from_numpy(hsi.abundance_gt)
        abundance_GT = torch.reshape(abundance_GT, (col * line, endmember_number))
        original_HSI = torch.from_numpy(data)
        original_HSI = torch.reshape(original_HSI.T, (band_number, col, line))
        abundance_GT = torch.reshape(abundance_GT.T, (endmember_number, col, line))

        GT_endmember = hsi.gt.T
        EM = scio.loadmat('bundles_' + case + '.mat')
        EM_bundles = EM['bundleLibs']
        EM_bundles = torch.from_numpy(EM_bundles).float()

        net = Unmixing(band_number, endmember_number, drop_out, col, line).to(device)

        def weights_init(m):
            nn.init.kaiming_normal_(net.SpectralLayer3[0].weight.data)
            nn.init.kaiming_normal_(net.SpectralLayer3[3].weight.data)
            nn.init.kaiming_normal_(net.SpectralLayer3[6].weight.data)
            nn.init.kaiming_normal_(net.SpectralLayer3[9].weight.data)

        net.apply(weights_init)
        model_dict = net.state_dict()
        net.load_state_dict(model_dict)
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)


        original_HSI = original_HSI.unsqueeze(0).to(device)
        EM_bundles = EM_bundles.unsqueeze(0).to(device)


        Label_train = Data.TensorDataset(original_HSI, EM_bundles)
        train_loader = Data.DataLoader(Label_train, batch_size=batch_size, shuffle=True)

        losses = []
        t1 = time()
        for epoch in tqdm(range(EPOCH)):
            for i, traindata in enumerate(train_loader):
                x, EM = traindata


                net.train().to(device)
                torch.cuda.empty_cache()

                en_abundance, reconstruction_result, reconstruction_result2, end = net(original_HSI, EM_bundles)
                SAD = reconstruction_SADloss(x, reconstruction_result)
                reconstruction_result1 = torch.reshape(reconstruction_result, (1, band_number, col, line))
                reconstruction_result2 = torch.reshape(reconstruction_result2, (1, band_number, col, line))
                MSE = ((reconstruction_result1 - x) ** 2).sum() / x.shape[1] / (col*line)
                MSE2 = ((reconstruction_result2 - x) ** 2).sum() / x.shape[1] / (col*line)

                endmember_hat = end.transpose(1, 0).unsqueeze(2).unsqueeze(3)
                em_bar = endmember_hat.mean(dim=1, keepdim=True)
                loss_minvol = ((endmember_hat- em_bar) ** 2).sum() / endmember_number / band_number

                total_loss = lam * loss_minvol + gam * MSE + gam2 * MSE2 +beta * SAD

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

            losses.append(total_loss.detach().cpu().numpy())
        t2 = time()
        t = t2 - t1
        print(t)

        en_abundance, reconstruction_result, reconstruction_result2, end= net(original_HSI, EM_bundles)
        en_abundance = torch.squeeze(en_abundance)

        en_abundance = torch.permute(en_abundance,(0,2,1))
        en_abundance = torch.reshape(en_abundance, [endmember_number, col * line])
        abundance_GT = torch.reshape(abundance_GT, [endmember_number, col * line])
        en_abundance = en_abundance.cpu().detach().numpy()
        abundance_GT = abundance_GT.cpu().detach().numpy()

        endmember_hat = end.transpose(1, 0).unsqueeze(2).unsqueeze(3).cpu().detach().numpy()
        endmember_hat = np.squeeze(endmember_hat)

        dev = np.zeros([endmember_number, endmember_number])
        for i in range(endmember_number):
            for j in range(endmember_number):
                dev[i, j] = np.mean((en_abundance[i, :] - abundance_GT[j, :]) ** 2)
        pos = np.argmin(dev, axis=0)  # 求最小值的索引
        A_hat = en_abundance[pos, :]

        deve = np.zeros([endmember_number, endmember_number])
        for i in range(endmember_number):
            for j in range(endmember_number):
                deve[i, j] = np.mean((GT_endmember[:, i] - endmember_hat[:, i]) ** 2)
        pose = np.argmin(deve, axis=0)
        EM_hat = endmember_hat[:, pos]

        em_sad, asad_em, armse_em, class_rmse, armse_a, armse_a1 = result_em(EM_hat, GT_endmember,
                                                                                              A_hat, abundance_GT)

        scio.savemat(mat_folder + '/' + method_name + 'loss' + str(run) + '.mat', {'loss': losses})
        scio.savemat(mat_folder + '/' + method_name + '_run' + str(run) + '.mat', {'A': A_hat,
                                                                                   'E': EM_hat,
                                                                                   })



        torch.cuda.empty_cache()

        return em_sad, asad_em, armse_em, class_rmse, armse_a, armse_a1


if __name__ == '__main__':
    em_sad, asad_em, armse_em, class_rmse, armse_a, armse_a1 = train(case)


    print('*' * 70)
    print('RESULTS:')
    print('-' * 50)
    print('em_SAD', em_sad)
    print('em_aSAD', asad_em)
    print('-' * 50)
    print('ab_RMSE', class_rmse)
    print('ab_aRMSE:', armse_a)
    print('-' * 50)