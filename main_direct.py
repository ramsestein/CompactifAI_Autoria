#!/usr/bin/env python3
"""
CompactadorAI Direct Evaluation Suite
Sistema principal de evaluación sin lm_eval
"""

import os
import sys
import argparse
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from rich import print as rprint
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn
from rich.table import Table
from datasets import load_dataset
import time

# Importar el sistema de evaluación directa
from direct_evaluation import run_direct_evaluation

#set COMPACTIF_API_KEY=d8fe9613-30d9-4c9b-bc31-b1e2398e9d67
console = Console()

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════

# Configuraciones especiales para datasets

DATASET_CONFIGS = {

    "arc_challenge": ("ai2_arc", "ARC-Challenge"),

    "arc_easy": ("ai2_arc", "ARC-Easy"),

    "mmlu": ("cais/mmlu", "all"),

    "triviaqa": ("trivia_qa", "rc"),

    "aqua_rat": ("deepmind/aqua_rat", "raw"),

    "medqa_4options": ("GBaker/MedQA-USMLE-4-options", None),

    "scienceqa": ("derek-thomas/ScienceQA", None),

    "finqa": ("dreamerdeo/finqa", None),

        # Medicina

    "pubmed_qa": ("pubmed_qa", "pqa_labeled"),

    "medalpaca/medical_meadow_medqa": ("medalpaca/medical_meadow_medqa", None),

    

    # Finanzas

    "financial_phrasebank": ("financial_phrasebank", "sentences_allagree"),

    

    # Legal

    "casehold/casehold": ("casehold/casehold", None),

    "pile-of-law/pile-of-law": ("pile-of-law/pile-of-law", "default"),

    

    # Química

    "deepchem/moleculenet": ("deepchem/moleculenet", "bbbp"),  # Binary blood-brain barrier

    

    # Física

    "camel-ai/physics": ("camel-ai/physics", None),

}

# Datasets disponibles organizados por categorías

DATASET_CATEGORIES = {

    "reasoning": ["arc_challenge", "arc_easy", "commonsense_qa"],

    "knowledge": ["openbookqa", "mmlu", "triviaqa"],

    "math": ["gsm8k", "math_qa", "aqua_rat"],

    "language": ["boolq", "squad_v2", "quac"],

    "medical": [

        "medmcqa",

        "GBaker/MedQA-USMLE-4-options",

        "pubmed_qa",

        "health_fact",

        "allenai/scifact"

    ],

    "finance": [

        "FinGPT/fingpt-fiqa_qa",

        "financial_phrasebank",

        "zeroshot/twitter-financial-news-sentiment",

        "gbharti/finance-alpaca"

    ],

    "physics": [

        "camel-ai/physics",

        "jilp00/YouToks-Instruct-Quantum-Physics-III",

        "derek-thomas/ScienceQA"

    ],

    "legal": [

        "casehold/casehold",

        "pile-of-law/pile-of-law",

        "lexlms/legal_lexglue"

    ],

    "chemistry": [

        "deepchem/moleculenet",

        "kjappelbaum/chemnlp",

        "osunlp/SMolInstruct"

    ],

    "specialized": [

        # Mix de los más especializados

        "medmcqa",                   # Medicina

        "FinGPT/fingpt-fiqa_qa",     # Finanzas

        "camel-ai/physics",          # Física

        "casehold/casehold",         # Legal

        "deepchem/moleculenet",      # Química

        "climate_fever",             # Clima

        "codeparrot/github-code"     # Programación

    ],

    "all": [

        # Datasets generales verificados


        "openbookqa", "gsm8k", "mmlu",

        "boolq", "squad_v2", "arc_challenge",

    ]

}

# Configuraciones de modelos
MODEL_CONFIGS = [
    {
        "name": "llama3_8b",
        "base": "llama-3-1-8b",                # Modelo base en CompactifAI
        "slim": "cai-llama-3-1-8b-slim"        # Modelo slim en CompactifAI
    },
    {
        "name": "llama4",
        "base": "llama-4-scout",               # Modelo base en CompactifAI
        "slim": "cai-llama-4-scout-slim"       # Modelo slim en CompactifAI
    },
    {
        "name": "mistral",
        "base": "mistral-small-3-1",               # Modelo base en CompactifAI
        "slim": "cai-mistral-small-3-1-slim"       # Modelo slim en CompactifAI
    },
    {
        "name": "control_llama3_8b",
        "base": "llama-3-1-8b",                # Modelo base en CompactifAI
        "slim": "llama-3-1-8b"        # Modelo slim en CompactifAI
    },
    {
        "name": "control_llama4",
        "base": "llama-4-scout",               # Modelo base en CompactifAI
        "slim": "llama-4-scout"       # Modelo slim en CompactifAI
    },
    {
        "name": "control_mistral",
        "base": "mistral-small-3-1",               # Modelo base en CompactifAI
        "slim": "mistral-small-3-1"      # Modelo slim en CompactifAI
    },
]

# Temperaturas a evaluar
TEMPERATURES = [0.1, 0.5, 1.0]


# ═══════════════════════════════════════════════════════════════════════════
# FUNCIONES DE VERIFICACIÓN DE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

def get_dataset_load_config(dataset_name: str) -> Tuple[str, Optional[str]]:
    """Obtiene la configuración correcta para cargar un dataset"""
    if dataset_name in DATASET_CONFIGS:
        return DATASET_CONFIGS[dataset_name]
    return dataset_name, None


def check_single_dataset(dataset_name: str) -> Tuple[bool, str, Optional[str]]:
    """
    Verifica si un dataset está disponible y devuelve su configuración correcta
    
    Returns:
        (success, path, config): Tupla con éxito, path correcto y configuración
    """
    path, config = get_dataset_load_config(dataset_name)
    
    try:
        # Intenta cargar con streaming para ser más rápido
        if config:
            dataset = load_dataset(path, config, streaming=True, split="train")
        else:
            dataset = load_dataset(path, streaming=True, split="train")
        
        # Intenta acceder a un ejemplo para verificar que funciona
        next(iter(dataset))
        
        return True, path, config
        
    except Exception as e:
        # Si falla, intenta sin config en caso de que el nombre sea diferente
        if config and path != dataset_name:
            try:
                dataset = load_dataset(dataset_name, streaming=True, split="train")
                next(iter(dataset))
                return True, dataset_name, None
            except:
                pass
        
        return False, None, None


def verify_datasets(dataset_list: List[str], show_progress: bool = True) -> Dict:
    """
    Verifica una lista de datasets y devuelve un informe
    
    Returns:
        Dict con 'working', 'failing' y 'configs'
    """
    results = {
        "working": [],
        "failing": [],
        "configs": {}
    }
    
    console.print("\n[yellow]Verificando disponibilidad de datasets...[/yellow]\n")
    
    table = Table(title="Verificación de Datasets")
    table.add_column("Dataset", style="cyan", width=25)
    table.add_column("Estado", justify="center", width=10)
    table.add_column("Configuración", style="dim", width=45)
    
    for dataset in dataset_list:
        success, path, config = check_single_dataset(dataset)
        
        if success:
            results["working"].append(dataset)
            status = "[green]✓[/green]"
            
            if path != dataset or config:
                config_str = f"load_dataset('{path}'"
                if config:
                    config_str += f", '{config}'"
                config_str += ")"
                
                results["configs"][dataset] = {
                    "path": path,
                    "config": config
                }
            else:
                config_str = f"load_dataset('{dataset}')"
        else:
            results["failing"].append(dataset)
            status = "[red]✗[/red]"
            config_str = "No disponible"
        
        table.add_row(dataset, status, config_str)
        
        if show_progress:
            time.sleep(0.1)  # Pequeña pausa para no saturar
    
    console.print(table)
    
    # Resumen
    console.print(f"\n[green]✅ Disponibles:[/green] {len(results['working'])}")
    console.print(f"[red]❌ No disponibles:[/red] {len(results['failing'])}")
    
    if results["failing"]:
        console.print(f"\n[yellow]⚠️  Datasets no disponibles:[/yellow] {', '.join(results['failing'])}")
        console.print("[dim]Estos datasets serán omitidos de la evaluación[/dim]")
    
    return results


def prepare_dataset_names_for_evaluation(datasets: List[str], configs: Dict) -> List[str]:
    """
    Prepara los nombres de datasets para la evaluación, aplicando las configuraciones necesarias
    
    Returns:
        Lista de strings con formato "path:config" cuando sea necesario
    """
    prepared_datasets = []
    
    for dataset in datasets:
        if dataset in configs:
            path = configs[dataset]["path"]
            config = configs[dataset]["config"]
            if config:
                # Formato especial para datasets con configuración
                prepared_datasets.append(f"{path}:{config}")
            else:
                prepared_datasets.append(path)
        else:
            prepared_datasets.append(dataset)
    
    return prepared_datasets


# ═══════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════

def check_environment():
    """Verifica el entorno y credenciales"""
    
    issues = []
    
    # Verificar Python
    if sys.version_info < (3, 8):
        issues.append(f"Python {sys.version_info.major}.{sys.version_info.minor} (requiere 3.8+)")
    
    # Verificar API key
    api_key = os.getenv("COMPACTIF_API_KEY")
    if not api_key:
        issues.append("COMPACTIF_API_KEY no configurada")
    
    # Verificar paquetes críticos
    try:
        import pandas
        import numpy
        import openai
        import datasets
        import rouge_score
        import nltk
    except ImportError as e:
        issues.append(f"Paquete faltante: {str(e).split()[-1]}")
    
    if issues:
        console.print("\n[red]❌ Problemas detectados:[/red]")
        for issue in issues:
            console.print(f"  • {issue}")
        return False
    
    console.print("[green]✅ Entorno verificado correctamente[/green]")
    return True


def print_configuration(args, datasets_filtered: List[str] = None):
    """Muestra la configuración de evaluación"""
    
    table = Table(title="Configuración de Evaluación", show_header=False)
    table.add_column("Parámetro", style="cyan")
    table.add_column("Valor", style="yellow")
    
    # Determinar modelo
    model_config = MODEL_CONFIGS[args.model_idx]
    table.add_row("Modelo", model_config["name"])
    table.add_row("Base ID", model_config["base"])
    table.add_row("Slim ID", model_config["slim"])
    
    # Datasets
    if datasets_filtered:
        datasets_str = f"{len(datasets_filtered)} datasets verificados"
    elif args.category == "custom":
        datasets_str = ", ".join(args.datasets)
    else:
        datasets_str = f"{args.category} ({len(DATASET_CATEGORIES[args.category])} datasets)"
    table.add_row("Datasets", datasets_str)
    
    # Otros parámetros
    table.add_row("Ejemplos/dataset", str(args.examples))
    table.add_row("Temperatura", str(args.temperature))
    table.add_row("Workers", str(args.workers))
    table.add_row("Output", args.output)
    
    console.print(table)


def run_evaluation_with_progress(args, datasets: List[str], dataset_configs: Dict):
    """Ejecuta la evaluación con indicador de progreso"""
    
    model_config = MODEL_CONFIGS[args.model_idx]
    
    # Crear directorio de salida con timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{args.output}/{model_config['name'].replace(' ', '_')}_{timestamp}"
    
    console.print(f"\n[cyan]Iniciando evaluación...[/cyan]")
    console.print(f"Output: {output_dir}\n")
    
    # Preparar nombres de datasets con configuraciones
    prepared_datasets = prepare_dataset_names_for_evaluation(datasets, dataset_configs)
    
    with Progress(
        SpinnerColumn(),
        "[progress.description]{task.description}",
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        task = progress.add_task(
            f"Evaluando {len(datasets)} datasets...", 
            total=None
        )
        
        try:
            # Llamar a run_direct_evaluation sin dataset_configs
            results = run_direct_evaluation(
                api_key=os.getenv("COMPACTIF_API_KEY"),
                base_model=model_config["base"],
                slim_model=model_config["slim"],
                datasets=prepared_datasets,  # Usar datasets preparados
                temperature=args.temperature,
                examples_per_dataset=args.examples
            )
            
            progress.update(task, completed=True)
            
            return results, output_dir
            
        except Exception as e:
            progress.stop()
            console.print(f"\n[red]❌ Error durante evaluación: {e}[/red]")
            raise


def print_final_summary(results: Dict, output_dir: str):
    """Imprime resumen final de resultados"""
    
    console.print("\n[bold green]✅ EVALUACIÓN COMPLETADA[/bold green]\n")
    
    if results.get("comparisons"):
        # Tabla de resumen
        table = Table(title="Resumen de Resultados")
        table.add_column("Dataset", style="cyan")
        table.add_column("Accuracy Δ", justify="right")
        table.add_column("F1 Δ", justify="right")
        table.add_column("Latency ↓", justify="right")
        table.add_column("Veredicto")
        
        for comp in results["comparisons"]:
            # Determinar veredicto
            acc_ok = comp["accuracy_diff"] >= -0.05  # Max 5% degradación
            lat_ok = comp["latency_improvement"] > 0
            
            if acc_ok and lat_ok:
                verdict = "[green]✅ Óptimo[/green]"
            elif acc_ok:
                verdict = "[yellow]⚠️ Aceptable[/yellow]"
            else:
                verdict = "[red]❌ Revisar[/red]"
            
            table.add_row(
                comp["dataset"],
                f"{comp['accuracy_diff']:.3f}",
                f"{comp['f1_diff']:.3f}",
                f"{comp['latency_improvement']:.1f}%",
                verdict
            )
        
        console.print(table)
    
    console.print(f"\n📁 Resultados guardados en: [cyan]{output_dir}[/cyan]")
    console.print("\nArchivos generados:")
    console.print("  • */base_results.csv - Resultados detallados modelo base")
    console.print("  • */slim_results.csv - Resultados detallados modelo slim")
    console.print("  • */metrics_summary.json - Métricas por dataset")
    console.print("  • final_report_*.txt - Reporte consolidado")


# ═══════════════════════════════════════════════════════════════════════════
# MODOS DE EVALUACIÓN
# ═══════════════════════════════════════════════════════════════════════════

def quick_test():
    """Ejecuta una prueba rápida con configuración mínima"""
    
    console.print("\n[yellow]🚀 MODO PRUEBA RÁPIDA[/yellow]")
    console.print("Evaluando 3 datasets con 20 ejemplos cada uno...\n")
    
    # Configuración de prueba
    args = argparse.Namespace(
        model_idx=0,  # Llama 3.1 8B
        category="custom",
        datasets=["arc_easy", "boolq", "commonsense_qa"],
        examples=20,
        temperature=0.7,
        workers=3,
        output="quick_test_results"
    )
    
    # Verificar datasets
    verification = verify_datasets(args.datasets)
    
    if not verification["working"]:
        console.print("[red]❌ Ningún dataset disponible para la prueba[/red]")
        return
    
    args.datasets = verification["working"]
    print_configuration(args, args.datasets)
    
    if console.input("\n¿Continuar? ([green]s[/green]/n): ").lower() != 'n':
        results, output_dir = run_evaluation_with_progress(args, args.datasets, verification["configs"])
        print_final_summary(results, output_dir)


def interactive_mode():
    """Modo interactivo con menú"""
    
    console.print("\n[bold cyan]CompactadorAI - Evaluación Interactiva[/bold cyan]\n")
    
    # Seleccionar modelo
    console.print("[yellow]1. Selecciona el modelo:[/yellow]")
    for i, config in enumerate(MODEL_CONFIGS):
        console.print(f"  {i+1}. {config['name']}")
    
    model_choice = console.input("\nModelo (1-6): ")
    model_idx = int(model_choice) - 1
    
    # Seleccionar datasets
    console.print("\n[yellow]2. Selecciona categoría de datasets:[/yellow]")
    categories = list(DATASET_CATEGORIES.keys())
    for i, cat in enumerate(categories):
        count = len(DATASET_CATEGORIES[cat])
        console.print(f"  {i+1}. {cat.capitalize()} ({count} datasets)")
    
    cat_choice = console.input(f"\nCategoría (1-{len(categories)}): ")
    category = categories[int(cat_choice) - 1]
    
    '''
    # Verificar datasets de la categoría
    datasets_to_check = DATASET_CATEGORIES[category]
    verification = verify_datasets(datasets_to_check)
    
    if not verification["working"]:
        console.print("[red]❌ Ningún dataset disponible en esta categoría[/red]")
        return
    '''
    # Obtener datasets de la categoría sin verificar
    datasets = DATASET_CATEGORIES[category]

    # Número de ejemplos
    console.print("\n[yellow]3. Número de ejemplos por dataset:[/yellow]")
    console.print("  1. Rápido (50 ejemplos)")
    console.print("  2. Normal (100 ejemplos)")
    console.print("  3. Completo (200 ejemplos)")
    
    ex_choice = console.input("\nEjemplos (1-3): ")
    examples_map = {"1": 50, "2": 100, "3": 200}
    examples = examples_map.get(ex_choice, 100)
    
    '''
    # Confirmar
    args = argparse.Namespace(
        model_idx=model_idx,
        category=category,
        datasets=verification["working"],
        examples=examples,
        temperature=0.7,
        workers=5,
        output="evaluation_results"
    )
    
    console.print("\n[cyan]Configuración seleccionada:[/cyan]")
    print_configuration(args, verification["working"])
    
    if console.input("\n¿Iniciar evaluación? ([green]s[/green]/n): ").lower() != 'n':
        results, output_dir = run_evaluation_with_progress(args, verification["working"], verification["configs"])
        print_final_summary(results, output_dir)
    '''
    args = argparse.Namespace(
        model_idx=model_idx,
        category=category,
        datasets=datasets,  # Usar datasets directamente
        examples=examples,
        temperature=1.0,
        workers=5,
        output="evaluation_results"
    )

    console.print("\n[cyan]Configuración seleccionada:[/cyan]")
    print_configuration(args)

    if console.input("\n¿Iniciar evaluación? ([green]s[/green]/n): ").lower() != 'n':
        results, output_dir = run_evaluation_with_progress(args, datasets, {})
        print_final_summary(results, output_dir)

# ═══════════════════════════════════════════════════════════════════════════
# FUNCIÓN PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Función principal con argumentos CLI"""
    
    parser = argparse.ArgumentParser(
        description="CompactadorAI Direct Evaluation Suite - Sin lm_eval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Prueba rápida
  python main_direct.py --quick
  
  # Modo interactivo
  python main_direct.py --interactive
  
  # Evaluar modelo específico
  python main_direct.py --model 0 --category reasoning --examples 100
  
  # Datasets personalizados
  python main_direct.py --model 1 --datasets arc_easy gsm8k --examples 50
  
  # Verificar datasets disponibles
  python main_direct.py --verify-datasets --category all
        """
    )
    
    # Modos especiales
    parser.add_argument("--quick", action="store_true", help="Ejecutar prueba rápida")
    parser.add_argument("--interactive", action="store_true", help="Modo interactivo")
    parser.add_argument("--verify-datasets", action="store_true", 
                       help="Solo verificar disponibilidad de datasets")
    
    # Configuración de evaluación
    parser.add_argument("--model", type=int, choices=range(len(MODEL_CONFIGS)), default=0,
                       dest="model_idx", help="Índice del modelo")
    parser.add_argument("--category", choices=list(DATASET_CATEGORIES.keys()),
                       default="reasoning", help="Categoría de datasets")
    parser.add_argument("--datasets", nargs="+", help="Lista personalizada de datasets")
    parser.add_argument("--examples", type=int, default=100,
                       help="Número de ejemplos por dataset")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Temperatura para generación")
    parser.add_argument("--workers", type=int, default=5,
                       help="Workers paralelos para evaluación")
    parser.add_argument("--output", default="evaluation_results",
                       help="Directorio de salida")
    
    args = parser.parse_args()
    
    # Banner
    console.print("\n[bold cyan]═══════════════════════════════════════════════════════════════")
    console.print("[bold cyan]     CompactadorAI Direct Evaluation Suite")
    console.print("[bold cyan]     Sistema de evaluación sin lm_eval")
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════\n")
    
    # Verificar entorno
    if not check_environment():
        console.print("\n[red]Por favor, resuelve los problemas antes de continuar.[/red]")
        sys.exit(1)
    
    # Solo verificar datasets si se solicita
    if args.verify_datasets:
        if args.datasets:
            datasets_to_verify = args.datasets
        else:
            datasets_to_verify = DATASET_CATEGORIES[args.category]
        
        verify_datasets(datasets_to_verify)
        sys.exit(0)
    
    # Ejecutar modo correspondiente
    try:
        if args.quick:
            quick_test()
        elif args.interactive:
            interactive_mode()
        else:
            # Modo CLI normal
            if args.datasets:
                args.category = "custom"
                datasets_to_check = args.datasets
            else:
                datasets_to_check = DATASET_CATEGORIES[args.category]
            
            # Verificar datasets antes de la evaluación
            verification = verify_datasets(datasets_to_check)
            
            if not verification["working"]:
                console.print("[red]❌ No hay datasets disponibles para evaluar[/red]")
                sys.exit(1)
            
            # Actualizar lista de datasets con los que funcionan
            datasets_filtered = verification["working"]
            
            print_configuration(args, datasets_filtered)
            
            if os.getenv("NO_CONFIRM") != "true":
                if console.input("\n¿Continuar? ([green]s[/green]/n): ").lower() == 'n':
                    console.print("[yellow]Evaluación cancelada[/yellow]")
                    sys.exit(0)
            
            results, output_dir = run_evaluation_with_progress(args, datasets_filtered, verification["configs"])
            print_final_summary(results, output_dir)
            
    except KeyboardInterrupt:
        console.print("\n[yellow]Evaluación interrumpida por el usuario[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error inesperado: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # Necesario para multiprocessing en Windows
    mp.freeze_support()
    main()