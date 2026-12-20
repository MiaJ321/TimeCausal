import argparse
from pathlib import Path
import sys


class CausalGenerator:
    def __init__(self, dataset_name="weather",city_name=None):
        self.dataset_name = dataset_name.lower()

        if self.dataset_name == "weather":
            self.variable_names = [
                "Humidity",         
                "Air Pressure",
                "Temperature",     
                "Wind Speed",       
                "Wind Direction",   
                "Rain" 
            ]
        elif self.dataset_name == "finance":
            self.variable_names = [
                "SP500",
                "VIX",
                "Nikkei_225",
                "FTSE_100",
                "Gold_Futures",
                "Crude_Oil_Futures",
                "EUR_USD",
                "USD_JPY",
                "USD_CNY",
            ]
        elif self.dataset_name == "healthcare":
            if city_name == "mortality":
                self.variable_names = [
                    "Influenza_Deaths",
                    "Pneumonia_Deaths",
                    "All_Deaths",
                    "P_I_Death_Percent",
                    "Label"
                ]
            elif city_name == "positive":
                self.variable_names = [
                    "total_specimens",
                    "total_a",
                    "total_b",
                    "pos_rate",
                    "a_rate",
                    "b_rate",
                    "Label"  
                ]                
        else:
            raise ValueError(f"No: {dataset_name}. Yes: 'weather', 'finance', 'healthcare'")
        
        self.base_dir = Path(__file__).parent.absolute()

    def run(self, graph_sparsity_factor, max_epochs, city_name, *, data_root=None,
            output_path=None, accelerator='auto'):
        import lightning as L
        import torch

        from .auglag.AuglagLRConfig import AuglagLRConfig
        from .data.FinanceDataConfig import FinanceDataConfig
        from .data.FinanceDataModule import FinanceDataModule
        from .data.HealthcareDataConfig import HealthcareDataConfig
        from .data.HealthcareDataModule import HealthcareDataModule
        from .data.WeatherDataConfig import WeatherDataConfig
        from .data.WeatherDataModule import WeatherDataModule
        from .model.CauseMulti import Cause_Multi
        from .model.ModelTrainer import ModelTrainer
        from .model.modules.scm.Rhino import Rhino
        from .model.modules.scm.RhinoSCM import RhinoSCM
        from .model.modules.scm.likelihood.TemporalConditionalSplineFlow import TemporalConditionalSplineFlow
        from .model.modules.scm.likelihood.TemporalHyperNet import TemporalHyperNet
        from .model.modules.variational.Alpha import Alpha
        from .model.modules.variational.F_encoder_dv import F_encoder_dv
        from .model.modules.variational.SpatialFactors import SpatialFactors

        print(f"\n--- Generator Start: Indicator={city_name}, Sparsity={graph_sparsity_factor}, Epochs={max_epochs} ---")

        self.output_txt_path = str(output_path or f"{self.dataset_name}_causal_probability_relationships_{city_name}.txt")
        output_dir = Path(output_path).parent if output_path else self.base_dir

        # Set up paths
        base_dir = self.base_dir
        if data_root is None:
            bundled_data = base_dir / 'dataset'
            data_root = bundled_data if bundled_data.is_dir() else base_dir.parent / 'dataset'
        data_dir = Path(data_root) / self.dataset_name
    
        # Print information
        print(f"Starting causal analysis on {self.dataset_name} data...")
        print(f"Data directory: {data_dir}")
    
        # Create data config and module based on dataset type
        if self.dataset_name == "weather":
            data_config = WeatherDataConfig(
                city=city_name,
                lag=3,
                num_nodes=6,  # 5 weather variables + rain
                nx=1,
                ny=1,
                num_variates=6,
                seq_len=24
            )
            data_module = WeatherDataModule(
                data_dir=str(data_dir),
                data_config=data_config,
                batch_size=32
            )
        elif self.dataset_name == "finance":
            data_config = FinanceDataConfig(
                indicator=city_name,  # For finance, city_name is used as indicator name
                lag=3,
                num_nodes=9,  # 9 financial variables (excluding date column)
                nx=1,
                ny=1,
                num_variates=9,
                seq_len=20
            )
            data_module = FinanceDataModule(
                data_dir=str(data_dir),
                data_config=data_config,
                batch_size=32
            )
        elif self.dataset_name == "healthcare":
            if city_name == "mortality":
                data_config = HealthcareDataConfig(
                    indicator=city_name,  # For healthcare, city_name is used as indicator name (e.g., mortality, positive)
                    lag=3,
                    num_nodes=5,
                    nx=1,
                    ny=1,
                    num_variates=5,
                    seq_len=20
                )
                data_module = HealthcareDataModule(
                    data_dir=str(data_dir),
                    data_config=data_config,
                    batch_size=32
                )
            elif city_name == "positive":
                data_config = HealthcareDataConfig(
                    indicator=city_name,  # For healthcare, city_name is used as indicator name (e.g., mortality, positive)
                    lag=3,
                    num_nodes=7,
                    nx=1,
                    ny=1,
                    num_variates=7,
                    seq_len=20
                )
                data_module = HealthcareDataModule(
                    data_dir=str(data_dir),
                    data_config=data_config,
                    batch_size=32
                )
            else:
                raise ValueError(f"No: {city_name}")
        else:
            raise ValueError(f"No: {self.dataset_name}")
    
        # Prepare and setup the data
        print("Preparing data...")
        data_module.prepare_data()
        data_module.setup("fit")
        print("Data prepared successfully.")

        # Create SCM components
        lag = data_config.lag
        num_nodes = data_config.num_nodes
        nx_val = data_config.nx
        ny_val = data_config.ny
        num_variates = data_config.num_variates
    
        # Create decoder
        decoder = RhinoSCM(
            lag=lag,
            num_nodes=num_nodes,
            embedding_dim=32,
            skip_connection=False
        )
    
        # Create likelihood model
        hypernet = TemporalHyperNet(
            order='linear',
            lag=lag,
            data_dim=1,
            num_nodes=num_nodes,
            num_bins=8,
            skip_connection=False
        )
    
        likelihood_model = TemporalConditionalSplineFlow(hypernet=hypernet)
        
        # Create SCM model
        scm_model = Rhino(
            decoder=decoder,
            likelihood_model=likelihood_model
        )
        
        # Create spatial factors
        spatial_factors = SpatialFactors(
            num_variates=num_variates,
            num_nodes=num_nodes,
            nx=nx_val,
            ny=ny_val,
            spherical=False
        )
    
        # Create encoder
        f_tilde = F_encoder_dv(
            num_variates=num_variates,
            num_nodes=num_nodes,
            lag=lag,
            nx=nx_val,
            ny=ny_val,
            temperature=1
        )
        
        # Create alpha module
        alpha = Alpha(
            num_variates=num_variates,
            num_nodes=num_nodes,
            disjoint=True
        )

        print(f"Creating model with sparsity factor: {graph_sparsity_factor}...")
        model = Cause_Multi(
            lag=lag,
            num_nodes=num_nodes,
            nx=nx_val,
            ny=ny_val,
            num_variates=num_variates,
            scm_model=scm_model,
            spatial_factors=spatial_factors,
            f_tilde=f_tilde,
            alpha=alpha,
            graph_sparsity_factor=graph_sparsity_factor
        )

        training_config = AuglagLRConfig(
            lr_update_lag=500,
            lr_update_lag_best=500,
            lr_init_dict={
                "scm": 1e-3,
                "graph": 1e-3,
                "encoder": 1e-3,
                "spatial_factors": 1e-2,
                "spatial_decoder": 1e-3
            },
            aggregation_period=20,
            lr_factor=0.1,
            max_lr_down=3,
            penalty_progress_rate=0.65,
            safety_rho=1e13,
            safety_alpha=1e13,
            inner_early_stopping_patience=1500,
            max_outer_steps=50,
            patience_penalty_reached=100,
            patience_max_rho=3,
            penalty_tolerance=1e-5,
            max_inner_steps=4000,
            force_not_converged=False,
            init_rho=1,
            init_alpha=0
        )

        print("Creating ModelTrainer...")
        trainer_model = ModelTrainer(
            model=model,
            training_config=training_config,
            disable_auglag_epoch=200,
            compile=False
        )
        
        print(f"Initializing Trainer with max_epochs: {max_epochs}...")
        distributed = accelerator != 'cpu' and torch.cuda.device_count() > 1
        trainer = L.Trainer(
            accelerator=accelerator,
            devices="auto",
            max_epochs=max_epochs,
            enable_progress_bar=sys.stderr.isatty(),
            enable_model_summary=sys.stdout.isatty(),
            default_root_dir=str(output_dir / f"{self.dataset_name}_causal_results"),
            strategy='ddp_find_unused_parameters_true' if distributed else 'auto',
        )

        print("Training model...")
        trainer.fit(trainer_model, datamodule=data_module)
        print("Model training completed.")

        # The model is trained only on training and validation sets
        print("Extracting causal graph...")
        with torch.no_grad():
            G_prob = trainer_model.model.temporal_graph_dist.get_adj_matrix()
        
        self.save_causal_graph(G_prob[0], self.variable_names, graph_sparsity_factor, max_epochs)
        
        return self.output_txt_path
    
    def save_causal_graph(self, G, variable_names, sparsity=None, epochs=None):
        """
        Save the causal graph matrix to a file
        
        Args:
            G: The adjacency matrix of the causal graph [num_nodes x num_nodes]
            variable_names: List of variable names
            sparsity: Graph sparsity factor used
            epochs: Maximum epochs used
        """
        G_np = G.detach().cpu().numpy()
        
        # Create a human-readable representation
        with open(self.output_txt_path, 'w', encoding='utf-8') as f:
            if sparsity is not None and epochs is not None:
                f.write(f"Configuration: Sparsity={sparsity}, Epochs={epochs}\n")
            else:
                f.write(f"Configuration: (Not specified)\n")
            if self.dataset_name == "weather":
                dataset_title = "Weather"
            elif self.dataset_name == "finance":
                dataset_title = "Finance"
            elif self.dataset_name == "healthcare":
                dataset_title = "Healthcare"
            else:
                dataset_title = "Unknown"
            f.write(f"{dataset_title} Causal Probability Relationships\n")
            f.write("=====================================\n\n")
            
            # Print the matrix with row/column headers
            f.write("Adjacency Matrix:\n")
            f.write("  " + " ".join(f"{name[:7]:>7}" for name in variable_names) + "\n")
            
            for i, row in enumerate(G_np):
                f.write(f"{variable_names[i][:7]:>7} ")
                f.write(" ".join(f"{val:>7.3f}" for val in row))
                f.write("\n")
            
            f.write("\n\nInterpretation:\n")
            f.write("An entry (i,j) represents the probability that variable i causes variable j\n")
            f.write("Higher values indicate stronger causal relationships\n\n")
            
            # List all relationships by their probability strengths
            f.write("Causal relationships by probability strength:\n")
            
            # Create a list of all edges with their probabilities
            edges = []
            for i in range(G_np.shape[0]):
                for j in range(G_np.shape[1]):
                    if G_np[i, j] > 0.01:  # Only include non-negligible probabilities
                        edges.append((variable_names[i], variable_names[j], G_np[i, j]))
            
            # Sort edges by probability (highest first)
            edges.sort(key=lambda x: x[2], reverse=True)
            
            # Write sorted edges
            for source, target, prob in edges:
                f.write(f"- {source} → {target} (probability: {prob:.3f})\n")
                
            # Also categorize relationships by strength
            f.write("\nStrength categorization:\n")
            f.write("Strong (prob > 0.7):\n")
            for source, target, prob in [e for e in edges if e[2] > 0.7]:
                f.write(f"- {source} → {target} (probability: {prob:.3f})\n")
                
            f.write("\nModerate (0.3 < prob ≤ 0.7):\n")
            for source, target, prob in [e for e in edges if 0.3 < e[2] <= 0.7]:
                f.write(f"- {source} → {target} (probability: {prob:.3f})\n")
                
            f.write("\nWeak (0.01 < prob ≤ 0.3):\n")
            for source, target, prob in [e for e in edges if 0.01 < e[2] <= 0.3]:
                f.write(f"- {source} → {target} (probability: {prob:.3f})\n")


def main():
    parser = argparse.ArgumentParser(description='Fit a latent structural causal model and export its graph')
    parser.add_argument('--dataset', required=True, choices=[
        'weather_ny', 'weather_hs', 'finance_nikkei', 'healthcare_positive', 'healthcare_mortality',
    ])
    parser.add_argument('--data_root', type=Path)
    parser.add_argument('--output', type=Path, help='Path for the exported graph text file')
    parser.add_argument('--sparsity', type=float, default=15)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--accelerator', choices=['auto', 'cpu', 'gpu'], default='auto')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    domain, indicator = args.dataset.split('_', 1)
    output = CausalGenerator(domain, indicator).run(
        args.sparsity, args.epochs, indicator,
        data_root=args.data_root, output_path=args.output, accelerator=args.accelerator,
    )
    print(f'Exported causal graph to {output}')


if __name__ == '__main__':
    main()
