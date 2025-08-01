import os
import torch
import time

try:    
    from .utilities import scan_pt
except:
    from utilities import scan_pt

def check_integrity(pt_array: torch.Tensor) -> bool:
    '''
    检查一个torch.Tensor是否发生了损坏：有数据为inf或者nan。
    返回值：
        True 表示张量无损坏；
        False 表示张量中包含 NaN 或 Inf。
    '''
    return not (torch.isnan(pt_array).any() or torch.isinf(pt_array).any())


def read_pt(pt_path):
    pt = torch.load(pt_path, map_location="cpu")
    if isinstance(pt, dict):
        tensors = []
        for v in pt.values():
            tensors.append(v.flatten())
        # print(f"array:{len(arrays)}")
        pt_array = torch.cat(tensors)
    else:
        pt_array = pt.flatten()
    return pt_array


def quantize(pt_array:torch.Tensor,
          scaling = 1e6):
    if scaling is None:
        return pt_array
    quantized = torch.round(pt_array * scaling) / scaling
    
    return quantized

def cal_entropy(pt_path,scaling,abs_enabled):
    name = os.path.basename(pt_path)
    pt_array = read_pt(pt_path=pt_path)
    
    if abs_enabled:
        pt_array = torch.abs(pt_array)
        
    quantized = quantize(pt_array=pt_array,
                         scaling=scaling)
    
    if check_integrity(quantized):
        try:
            values, counts = torch.unique(quantized, return_counts=True)
            probs = counts.float() / counts.sum()
            entropy = -torch.sum(probs * torch.log2(probs)).item()
            return {"name":name,
                    "entropy":entropy}
        except Exception as e:
            print(e)
            return {"name":name,
                    "entropy":None}
    else:
        print("Tensor Integrity Lost! some values become inf or nan...")
        return {"name":name,
                "entropy":None}

def local_test():
    """
    本地测试函数
    """
    base_dir = "D:\\NYU_Files\\2025 SPRING\\Summer_Research\\新\\PYTHON\\QWEN\\dummy_files\\"
    avail_pt = scan_pt(base_dir=base_dir)
    print(f"found: {len(avail_pt)}")
    for pt_path in avail_pt:
        
        sacles = [int(256), int(1e6),int(1e5),int(1e4), None]
        for scale in sacles:
            start = time.time()
            result = cal_entropy(pt_path,
                                 scaling=scale,
                                 abs_enabled=False)
            end = time.time()
            time_used = end - start
            result["time_used"] = time_used
            result["scaling"] = scale
            
            with open("cal_entropy_dubug.txt", "a") as debug_f:
                debug_f.write(str(result))
                debug_f.write("\n")
    
    
local_test()