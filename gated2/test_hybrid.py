import os
import sys
import torch
import argparse

# Force Python to look at the benchmark directory BEFORE the system libraries
benchmark_path = '/home/mca/anushri_research_paper/project/recognition/deep-text-recognition-benchmark'
sys.path.insert(0, benchmark_path)

# Use absolute import from the benchmark folder
import test as model_test
from model import Model

def run_hybrid_evaluation():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_data', required=True)
    parser.add_argument('--saved_model', required=True)
    parser.add_argument('--Transformation', default='TPS')
    parser.add_argument('--FeatureExtraction', default='GatedCNN')
    parser.add_argument('--SequenceModeling', default='BiLSTM')
    parser.add_argument('--Prediction', default='Attn')
    parser.add_argument('--imgH', type=int, default=32)
    parser.add_argument('--imgW', type=int, default=100)
    parser.add_argument('--rgb', action='store_true')
    # CHANGED: 99 characters to match your checkpoint size
    parser.add_argument('--character', type=str, default='0123456789abcdefghijklmnopqrstuvwxyz!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ ')
    parser.add_argument('--sensitive', action='store_true')
    parser.add_argument('--PAD', action='store_true')
    parser.add_argument('--data_filtering_off', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=192)
    parser.add_argument('--num_fiducial', type=int, default=20)
    parser.add_argument('--input_channel', type=int, default=1)
    # CHANGED: Match the 256/512 dimensions from your error log
    parser.add_argument('--output_channel', type=int, default=256) 
    parser.add_argument('--hidden_size', type=int, default=256)

    opt = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = Model(opt)
    
    state_dict = torch.load(opt.saved_model, map_location=device)
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(new_state_dict)
    model = torch.nn.DataParallel(model).to(device)
    model.eval()

    print(f"--- Successfully Loaded Hybrid Combined 4 ---")
    model_test.test(opt, model)

if __name__ == '__main__':
    run_hybrid_evaluation()