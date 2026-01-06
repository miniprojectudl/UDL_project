from visualise import plot_results
from config import ExperimentConfig
import sys
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.size': 15,
    'axes.titlesize': 20,
    'axes.labelsize': 15,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 20,
    'figure.titlesize': 20
})

import numpy as np
from plot_exps_from_file import get_accuracies_from_file

def plot_compare(data_to_plot, path="./experiments", plot_std=True, min_acc=80.0):
    plt.figure(figsize=(10, 10))
    ids_str = ""
    for config, num_samples, accuracies in data_to_plot:
        mean_accs = np.mean(accuracies, axis=0)
        std_accs = np.std(accuracies, axis=0)
        ids_str += config.experiment_id + "_"
        label = config.experiment_id
        if "max_entropy" in config.experiment_id:
            label = "Max Entropy"
        elif "bald" in config.experiment_id:
            label = "BALD"
        elif "var_rat" in config.experiment_id:
            label = "Variation Ratio"
        elif "mean_std" in config.experiment_id:
            label = "Mean Std"
        elif "random" in config.experiment_id:
            label = "Random"
        if "deterministic" in config.experiment_id:
            label += " (Deterministic)"
        plt.plot(num_samples, mean_accs, label=label)
        if plot_std:
            plt.fill_between(num_samples, mean_accs - std_accs, mean_accs + std_accs, alpha=0.2)

    plt.ylim(min_acc, 100)

    plt.title('Acquisition Accuracy Comparison')
    plt.xlabel('Number of Training Samples')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()
    plt.savefig(path + "/" +str(min_acc) + "_" + ids_str + ".png")
    plt.show()

def main(config_paths):
    data_to_plot = []
    for path in config_paths:
        config = ExperimentConfig.load(path)
        num_samples, accuracies = get_accuracies_from_file(config.save_dir + "/" + "accuracies.txt")
        data_to_plot.append((config, num_samples, accuracies))

    plot_compare(data_to_plot)
    

if __name__ == "__main__":
    if len(sys.argv) > 1:
        config_paths = sys.argv[1:]
        main(config_paths)
    else:
        raise ValueError("No path was provided for the config file.")
