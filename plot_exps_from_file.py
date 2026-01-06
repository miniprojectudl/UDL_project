from visualise import plot_results
from config import ExperimentConfig
import sys



def get_accuracies_from_file(file_path):
    accuracies = []
    num_samples = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('num_data_sapmles:'):
                num_samples = [int(s) for s in line.split(' ')[1:]]
            elif line.startswith('run'):
                parts = line.split(' ')[1:]
                # i = int(parts[0])
                accsi = [float(s) for s in parts[1:]]
                accuracies.append(accsi)
                
    return num_samples, accuracies


def main(config_path):
    config = ExperimentConfig.load(config_path)
    num_samples, accuracies = get_accuracies_from_file(config.save_dir + "/" + "acuracies.txt")
    plot_results(config, num_samples, accuracies)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        raise ValueError("No path was provided for the config file.")
    
    main(config_path)