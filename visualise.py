import matplotlib.pyplot as plt
import numpy as np


def plot_results(config, num_samples, all_accs, plot_std=True, filename="accs_plot.png", title_type="Accuracy"):
    
    # xs = [config.start_dataset_size + i * config.num_added_points for i in range(config.acq_steps + 1)]

    mean_accs = np.mean(all_accs, axis=0)
    std_accs = np.std(all_accs, axis=0)

    plt.figure(figsize=(10, 6))
    plt.plot(num_samples, mean_accs, label='Mean ' + title_type)
    if plot_std:
        plt.fill_between(num_samples, mean_accs - std_accs, mean_accs + std_accs, alpha=0.2, label='Std Dev')
    plt.title(f'Acquisition {title_type} - {config.experiment_id}')
    plt.xlabel('Number of Training Samples')
    plt.ylabel(title_type)
    plt.legend()
    plt.grid()
    plt.savefig(config.save_dir + "/" + filename)
    plt.show()