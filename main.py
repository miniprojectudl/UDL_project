import os
from torchvision import transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from model_cnn import BCNN
from AL_pipeline import acquisition_train, acquisition_analytic_inference, acquisition_MFVI_inference
from noisy_mnist import load_noisy_mnist, NoisyMNIST
from dataset import ALData
from visualise import plot_results
from config import ExperimentConfig




def main(config: ExperimentConfig):
    print(f"Starting experiment: {config.experiment_id}")
    
    transform = transforms.ToTensor()


    train_dataset = MNIST(root='./data', train=True, download=True, transform=transform)

    if config.use_noisy_data:
        train_dataset = load_noisy_mnist()

    test_dataset = MNIST(root='./data', train=False, download=True, transform=transform)

    test_loader = DataLoader(test_dataset, batch_size=config.train_batch_size, shuffle=True)

    accs = []
    rmses = []
    with open(config.save_dir + "/" + "accuracies.txt", 'a') as file:
        num_samples = [str(config.start_dataset_size + i * config.num_added_points) for i in range(config.acq_steps + 1)]
        file.write("num_data_sapmles: " + " ".join(num_samples) + '\n')
        file.flush()
        os.fsync(file.fileno())
    if config.inference_type == "analytic" or config.inference_type == "MFVI":
        with open(config.save_dir + "/" + "rmses.txt", 'a') as file:
            num_samples = [str(config.start_dataset_size + i * config.num_added_points) for i in range(config.acq_steps + 1)]
            file.write("num_data_sapmles: " + " ".join(num_samples) + '\n')
            file.flush()
            os.fsync(file.fileno())
    for i in range(config.num_main_runs):
        print(f"Main Run {i+1}/{config.num_main_runs}")
        data = ALData(config, train_dataset, start_size=config.start_dataset_size)
        if config.inference_type != 'analytic' and config.inference_type != 'MFVI':
            accsi = acquisition_train(config, BCNN, data, test_loader)
            with open(config.save_dir + "/" + "accuracies.txt", 'a') as file:
                file.write("run " + str(i+1) + ": " + " ".join([str(ac) for ac in accsi]) + '\n')
                file.flush()
                os.fsync(file.fileno())
            accs.append(accsi)

    # plot_accs(config, num_samples, accs)
        else:
            if config.inference_type == "analytic":
                rmse, accsi = acquisition_analytic_inference(config, data, test_loader)
                with open(config.save_dir + "/" + "rmses.txt", 'a') as file:
                    file.write("run " + str(i+1) + ": " + " ".join([str(ac) for ac in rmse]) + '\n')
                    file.flush()
                    os.fsync(file.fileno())
                with open(config.save_dir + "/" + "accuracies.txt", 'a') as file:
                    file.write("run " + str(i+1) + ": " + " ".join([str(ac) for ac in accsi]) + '\n')
                    file.flush()
                    os.fsync(file.fileno())
                rmses.append(rmse)
                accs.append(accsi)
            elif config.inference_type == "MFVI":
                rmse, accsi = acquisition_MFVI_inference(config, data, test_loader)
                with open(config.save_dir + "/" + "rmses.txt", 'a') as file:
                    file.write("run " + str(i+1) + ": " + " ".join([str(ac) for ac in rmse]) + '\n')
                    file.flush()
                    os.fsync(file.fileno())
                with open(config.save_dir + "/" + "accuracies.txt", 'a') as file:
                    file.write("run " + str(i+1) + ": " + " ".join([str(ac) for ac in accsi]) + '\n')
                    file.flush()
                    os.fsync(file.fileno())
                rmses.append(rmse)
                accs.append(accsi)
    # plot_results(config, num_samples, rmses, filename="rmses_analytic_uncertainty.png", title_type='RMSE')
    plot_results(config, num_samples, accs, filename="accs_analytic_uncertainty.png")
                
    

if __name__ == "__main__":
    cfg = ExperimentConfig(
        experiment_id="exp_analytic_full_random",
        description="",
        acq_func="random",
        inference_type = "analytic",
        deterministic_test=False,
        acq_steps=100,
        num_main_runs=3
    )

    # cfg = ExperimentConfig(
    #     experiment_id="exp_analytic_full_outlier_no_pun",
    #     description="",
    #     acq_func="analytic_uncertainty",
    #     inference_type = "analytic",
    #     estimate_sigma_d=True,
    #     estimate_sigma_sq=False,
    #     outlier_filtering=False,
    #     use_noisy_data=True,
    #     save_chosen_images=True,
    #     acq_steps=100,
    #     num_main_runs=1
    # )

    # cfg = ExperimentConfig(
    #     experiment_id="exp_bald_outlier_no_pun",
    #     description="",
    #     acq_func="bald",
    #     # inference_type = "",
    #     estimate_sigma_d=True,
    #     estimate_sigma_sq=False,
    #     outlier_filtering=False,
    #     use_noisy_data=True,
    #     save_chosen_images=True,
    #     acq_steps=50,
    #     num_main_runs=1
    # )
    cfg.post_init()
    
    main(cfg)