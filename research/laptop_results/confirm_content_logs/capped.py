"""Runs a repo script with a cap on PyTorch's GPU memory, so its cache is emptied before it spills into Windows memory."""
import runpy, sys, torch
torch.cuda.set_per_process_memory_fraction(0.7)
sys.path.insert(0, "scripts")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
