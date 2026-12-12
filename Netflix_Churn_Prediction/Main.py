from pathlib import Path
from Source.Data_Explore import *

def main():
    base_directory = Path(__file__).resolve().parent
    file_path = base_directory/"Data_Set"/"netflix_customer_churn.csv"
    
    data = load_data(file_path)
    # dataset_view(data)
    # desc_statistic(data)
    # plot_distribution(data)
    target_distibution(data)

if __name__ == "__main__":
    main()


