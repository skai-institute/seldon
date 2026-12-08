#!/usr/bin/bash
#
#SBATCH --time=48:00:00
#SBATCH --account=caps
#SBATCH --partition=caps-gpu
#SBATCH --nodes=1
#SBATCH --mem=120g
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=train_tae
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/jackob/logs/tae_train_%A.out
#SBATCH --error=/scratch/jackob/logs/tae_train_%A.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=jackob@illinois.edu
date;hostname;pwd
source ~/.bashrc
unset TORCH_COMPILE_DISABLE
unset HYDRA_FULL_ERROR
unset CUDA_LAUNCH_BLOCKING
unset TORCH_USE_CUDA_DSA
#export CUDA_VISIBLE_DEVICES=0,1,2,3

#export TORCH_COMPILE_DISABLE='1'
#export HYDRA_FULL_ERROR='1'
#export CUDA_LAUNCH_BLOCKING='1'
#export TORCH_USE_CUDA_DSA='1'
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export PYTORCH_ALLOC_CONF='backend:cudaMallocAsync,pinned_use_cuda_host_register:True,pinned_num_register_threads:8,pinned_use_background_threads:8,throw_on_cudamalloc_oom:True'


echo "$CUDA_VISIBLE_DEVICES"
conda activate tae_refactor

export OMP_NUM_THREADS=16

batchsize="256"
encoder_dim="256"
input_dim="1"
decoder_dim="256"
latent_dim="6"
ode_dim=$encoder_dim
config_name="SELDON_2.0_S_E_UQ_C_test_new_rnn_ode"
config_name="SELDON_2.0_S_E_UQ_C_test_new_rnn_ode_class_conditional"
config_name="SELDON_2.0_S_E_UQ_C_with_transmission_delta"
config_name="SELDON_2.0_S_E_UQ_C_with_transmission_delta_refactored_lejepa_transformer"
config_name="SELDON_2.0_S_E_UQ_C_with_transmission_delta_refactored_lejepa_ODERNN"
#config_name="SELDON_2.0_S_E_UQ_C_with_transmission_delta_refactored_i2sb"
#config_name="SELDON_Recursive"
config_name="ModularSELDON"

HOSTNAME="$(hostname)"
if [[ $HOSTNAME == *"gh"* ]]; then
    sed -i -e 's/projects/taiga/g' "/projects/ncsa/caps/skai/software/Transient-Foundation-Model/TAE/configs/${config_name}.yaml"
else
    sed -i -e 's/taiga/projects/g' "/projects/ncsa/caps/skai/software/Transient-Foundation-Model/TAE/configs/${config_name}.yaml"
fi

#srun python train.py --config-name=light_curve_autoencoder_GRUODE trainer_params.devices=-1 trainer_params.num_nodes=$SLURM_NNODES dataset.config.batch_size=$batchsize model_params.config.encoder.config.input_dim=$input_dim model_params.config.encoder.config.hidden_dim=$encoder_dim model_params.config.decoder.config.hidden=$decoder_dim logging_params.name=BandAwareGRUODEVAE_${batchsize}_${encoder_dim}_${decoder_dim}
#srun python train.py --config-name=${config_name} trainer_params.devices=-1 trainer_params.num_nodes=$SLURM_NNODES dataset.config.batch_size=$batchsize model_params.config.encoder.config.embedder.config.input_dim=$input_dim model_params.config.encoder.config.embedder.config.output_dim=$encoder_dim model_params.config.decoder.config.hidden=$decoder_dim logging_params.name=${config_name}_b${batchsize}_e${encoder_dim}_d${decoder_dim}
#trainer_params.overfit_batches=1

#srun python train.py --config-name=${config_name} trainer_params.devices=1 trainer_params.num_nodes=$SLURM_NNODES global_params.latent_dim=$latent_dim dataset.config.batch_size=$batchsize global_params.hidden_size=$encoder_dim global_params.ode_size=$ode_dim model_params.config.decoder.config.hidden=$decoder_dim logging_params.name=${config_name}_l${latent_dim}_b${batchsize}_e${encoder_dim}_o${ode_dim}_d${decoder_dim}_roman_elasticc
srun python train.py --config-name=${config_name} trainer_params.devices=1 trainer_params.num_nodes=$SLURM_NNODES global_params.latent_dim=$latent_dim dataset.config.batch_size=$batchsize global_params.hidden_size=$encoder_dim global_params.ode_size=$ode_dim logging_params.name=${config_name}_l${latent_dim}_b${batchsize}_e${encoder_dim}_o${ode_dim}_d${decoder_dim}_elasticc_variable_star_lejepa
#srun python train.py --config-name=${config_name} trainer_params.devices=1 trainer_params.num_nodes=$SLURM_NNODES dataset.config.batch_size=$batchsize logging_params.name=${config_name}_l${latent_dim}_b${batchsize}_e${encoder_dim}_o${ode_dim}_d${decoder_dim}_roman_elasticc

rm core*
