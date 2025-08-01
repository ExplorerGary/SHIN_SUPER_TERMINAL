# run
import os
import torch
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from tqdm import tqdm
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse

try:
    from utilities.cal_entropy_2 import cal_entropy
except:
    from .utilities.cal_entropy_2 import cal_entropy
    
'''
cal_entropy(pt_path,scaling,abs_enabled):
return {"name":name,"entropy":entropy}

'''

from utilities.utilities import read_pt_from_csv,scan_pt
from utilities.ErrorLogger import ErrorLogger 

def main(scaling = None,abs_enabled = False, output_dir_name = None):
    fieldnames = ["name", "entropy"]
    
    info = f'''
abs enabled? -- {abs_enabled}
scale -- {scaling}
'''
    print(info)
    
    
    # 初始化路径
    base_dir = os.path.dirname(__file__)
    output_path = os.path.join(base_dir, "data_obtained")
    os.makedirs(output_path, exist_ok=True)
    BASE_DIR = "/gpfsnyu/scratch/zg2598/Qwen/OUT/COMMUNICATION_LOG/" if torch.cuda.is_available() else "D:\\NYU_Files\\2025 SPRING\\Summer_Research\\新\\PYTHON\\QWEN\\dummy_files" 
    Logger = ErrorLogger()

    # 系统信息
    total_cpus = multiprocessing.cpu_count()
    print(f"Total CPU cores available: {total_cpus}")
    max_workers = max(4, total_cpus - 2)
    print(f"Using {max_workers} worker processes")
    print("Running in local test mode" if not torch.cuda.is_available() else "Running on HPC")

    # 文件配置
    abs_flag = "ABS" if abs_enabled else "ORI"
    results_file = os.path.join(output_path, f"001_ENTROPY_{abs_flag}_SCALE_{output_dir_name}.csv")    
    chunk_size = 250
    avail_pt = sorted(scan_pt(base_dir=BASE_DIR))
    try:
        with open(results_file, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for i in tqdm(range(0, len(avail_pt), chunk_size), desc=f"Processing..."):
                batch = avail_pt[i:i + chunk_size]

                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(
                            cal_entropy,
                            os.path.join(BASE_DIR, path),
                            scaling=scaling,
                            abs_enabled = abs_enabled,
                        ): path
                        for path in batch
                    }

                    for future in tqdm(as_completed(futures), total=len(futures), desc="Processing files"):
                        path = futures[future]
                        try:
                            result = future.result()
                            writer.writerow(result)
                            csvfile.flush()
                        except Exception as e:
                            print(f"Error processing {path}: {e}")
                            Logger.record(f"Failed {path}: {str(e)}")

    except Exception as e:
        print(f"Fatal processing error: {e}")
        Logger.record(f"Fatal error: {str(e)}")
        return None

    print(f"\nProcessing complete! Results saved to {results_file}")
    return results_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling", type=float, default=None, required=False) # scaling的参数
    parser.add_argument("--abs_enabled", action="store_true", help="Enable abs() before entropy")
    parser.add_argument("--scaling_str", type=str, required=False, help="Original string of scaling (for dir name)", default=None)
    args_ = parser.parse_args()

    scaling = args_.scaling
    abs_enabled = args_.abs_enabled
    output_dir_name = args_.scaling_str
    
    main(scaling=scaling,
         abs_enabled=abs_enabled,
         output_dir_name=output_dir_name)
    
        



