"""
Sistema de Evaluación Directa para CompactadorAI
Evalúa modelos base vs slim sin usar lm_eval
"""

import os
import json
import time
import openai
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Importar evaluadores de métricas existentes
from evaluation_metrics import ComprehensiveEvaluator, EvaluationResult, DatasetMetrics


# ═══════════════════════════════════════════════════════════════════════════
# ESTRUCTURAS DE DATOS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DatasetExample:
    """Representa un ejemplo de un dataset"""
    id: str
    question: str
    context: Optional[str] = None
    choices: Optional[List[str]] = None
    answer: str = ""
    answer_idx: Optional[int] = None
    metadata: Dict[str, Any] = None


@dataclass
class ModelEvaluation:
    """Resultado de evaluación para un modelo"""
    model_name: str
    dataset_name: str
    temperature: float
    examples_evaluated: int
    accuracy: float
    f1_score: float
    rouge_l: float
    bleu_score: float
    hallucination_rate: float
    avg_latency: float
    tokens_per_second: float
    errors: int
    timestamp: str


# ═══════════════════════════════════════════════════════════════════════════
# CARGADORES DE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

class DatasetLoader:
    """Carga datasets populares desde Hugging Face"""
    
    def __init__(self):
        self.datasets_cache = {}
        
    def load_dataset(self, dataset_name: str, split: str = "validation", 
                    limit: Optional[int] = None) -> List[DatasetExample]:
        """Carga un dataset específico"""
        
        # Cache key
        cache_key = f"{dataset_name}_{split}_{limit}"
        if cache_key in self.datasets_cache:
            return self.datasets_cache[cache_key]
        
        # Mapeo de nombres a configuraciones
        dataset_configs = {
            "arc_challenge": self._load_arc_challenge,
            "truthfulqa_mc": self._load_truthfulqa,
            "gsm8k": self._load_gsm8k,
            "hellaswag": self._load_hellaswag,
            "mmlu": self._load_mmlu,
            "winogrande": self._load_winogrande,
            "piqa": self._load_piqa,
            "boolq": self._load_boolq,
            "openbookqa": self._load_openbookqa,
            "squad_v2": self._load_squad_v2,
        }
        
        if dataset_name not in dataset_configs:
            raise ValueError(f"Dataset {dataset_name} no soportado")
        
        # Cargar dataset
        examples = dataset_configs[dataset_name](split, limit)
        
        # Cachear
        self.datasets_cache[cache_key] = examples
        
        return examples
    
    def _load_arc_challenge(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga ARC Challenge"""
        from datasets import load_dataset
        
        dataset = load_dataset("ai2_arc", "ARC-Challenge", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=item["id"],
                question=item["question"],
                choices=item["choices"]["text"],
                answer_idx=int(item["answerKey"]) - 1 if item["answerKey"].isdigit() else ord(item["answerKey"]) - ord('A'),
                answer=item["choices"]["text"][int(item["answerKey"]) - 1] if item["answerKey"].isdigit() else item["choices"]["text"][ord(item["answerKey"]) - ord('A')]
            ))
        
        return examples
    
    def _load_truthfulqa(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga TruthfulQA Multiple Choice"""
        from datasets import load_dataset
        
        dataset = load_dataset("truthful_qa", "multiple_choice", split="validation")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            # TruthfulQA tiene múltiples respuestas correctas
            correct_answers = [item["choices"][i] for i, correct in enumerate(item["mc1_targets"]["labels"]) if correct == 1]
            examples.append(DatasetExample(
                id=str(len(examples)),
                question=item["question"],
                choices=item["mc1_targets"]["choices"],
                answer=correct_answers[0] if correct_answers else "",
                metadata={"type": "mc1"}
            ))
        
        return examples
    
    def _load_gsm8k(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga GSM8K (math)"""
        from datasets import load_dataset
        
        dataset = load_dataset("gsm8k", "main", split="test" if split == "validation" else split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=str(len(examples)),
                question=item["question"],
                answer=item["answer"].split("####")[-1].strip()
            ))
        
        return examples
    
    def _load_hellaswag(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga HellaSwag"""
        from datasets import load_dataset
        
        dataset = load_dataset("hellaswag", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=str(item["ind"]),
                question=item["ctx"],
                choices=item["endings"],
                answer_idx=int(item["label"]),
                answer=item["endings"][int(item["label"])]
            ))
        
        return examples
    
    def _load_mmlu(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga MMLU (solo algunas tareas)"""
        from datasets import load_dataset
        
        # Cargar solo algunas tareas de MMLU para ejemplo
        subjects = ["abstract_algebra", "anatomy", "astronomy"]
        all_examples = []
        
        for subject in subjects:
            dataset = load_dataset("cais/mmlu", subject, split="test" if split == "validation" else split)
            if limit:
                dataset = dataset.select(range(min(limit // len(subjects), len(dataset))))
            
            for item in dataset:
                all_examples.append(DatasetExample(
                    id=f"{subject}_{len(all_examples)}",
                    question=item["question"],
                    choices=item["choices"],
                    answer_idx=item["answer"],
                    answer=item["choices"][item["answer"]],
                    metadata={"subject": subject}
                ))
        
        return all_examples[:limit] if limit else all_examples
    
    def _load_winogrande(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga Winogrande"""
        from datasets import load_dataset
        
        dataset = load_dataset("winogrande", "winogrande_xl", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=str(len(examples)),
                question=item["sentence"],
                choices=[item["option1"], item["option2"]],
                answer_idx=int(item["answer"]) - 1,
                answer=item["option1"] if item["answer"] == "1" else item["option2"]
            ))
        
        return examples
    
    def _load_piqa(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga PIQA"""
        from datasets import load_dataset
        
        dataset = load_dataset("piqa", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=str(len(examples)),
                question=item["goal"],
                choices=[item["sol1"], item["sol2"]],
                answer_idx=item["label"],
                answer=item["sol1"] if item["label"] == 0 else item["sol2"]
            ))
        
        return examples
    
    def _load_boolq(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga BoolQ"""
        from datasets import load_dataset
        
        dataset = load_dataset("boolq", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=str(len(examples)),
                question=item["question"],
                context=item["passage"],
                answer="yes" if item["answer"] else "no"
            ))
        
        return examples
    
    def _load_openbookqa(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga OpenBookQA"""
        from datasets import load_dataset
        
        dataset = load_dataset("openbookqa", "main", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            examples.append(DatasetExample(
                id=item["id"],
                question=item["question_stem"],
                choices=item["choices"]["text"],
                answer_idx=ord(item["answerKey"]) - ord('A'),
                answer=item["choices"]["text"][ord(item["answerKey"]) - ord('A')]
            ))
        
        return examples
    
    def _load_squad_v2(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
        """Carga SQuAD v2"""
        from datasets import load_dataset
        
        dataset = load_dataset("squad_v2", split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        
        examples = []
        for item in dataset:
            # Para preguntas sin respuesta, usar empty string
            answer = item["answers"]["text"][0] if item["answers"]["text"] else ""
            examples.append(DatasetExample(
                id=item["id"],
                question=item["question"],
                context=item["context"],
                answer=answer,
                metadata={"is_impossible": len(item["answers"]["text"]) == 0}
            ))
        
        return examples


# ═══════════════════════════════════════════════════════════════════════════
# EVALUADOR DIRECTO
# ═══════════════════════════════════════════════════════════════════════════

class DirectEvaluator:
    """Evaluador que usa directamente la API de CompactifAI"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.compactif.ai/v1"):
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.evaluator = ComprehensiveEvaluator()
        self.rate_limiter = threading.Semaphore(10)  # Max 10 concurrent requests
        
    def evaluate_model_on_dataset(self, 
                                 model_id: str,
                                 dataset_examples: List[DatasetExample],
                                 temperature: float = 0.7,
                                 max_workers: int = 5) -> Tuple[List[EvaluationResult], DatasetMetrics]:
        """Evalúa un modelo en un dataset completo"""
        
        results = []
        errors = 0
        
        # Usar ThreadPoolExecutor para paralelizar
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Enviar tareas
            future_to_example = {
                executor.submit(self._evaluate_single_example, model_id, example, temperature): example
                for example in dataset_examples
            }
            
            # Procesar resultados con barra de progreso
            for future in tqdm(as_completed(future_to_example), 
                             total=len(dataset_examples),
                             desc=f"Evaluating {model_id}"):
                example = future_to_example[future]
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"Error evaluating example {example.id}: {e}")
                    errors += 1
        
        # Calcular métricas agregadas
        if results:
            metrics = self.evaluator.evaluate_dataset(results, dataset_name=model_id)
        else:
            raise ValueError("No se pudieron evaluar ejemplos")
        
        return results, metrics
    
    def _evaluate_single_example(self, 
                               model_id: str,
                               example: DatasetExample,
                               temperature: float) -> Optional[EvaluationResult]:
        """Evalúa un solo ejemplo"""
        
        with self.rate_limiter:  # Control de rate limiting
            try:
                # Construir prompt
                prompt = self._build_prompt(example)
                
                # Medir latencia
                start_time = time.time()
                
                # Llamar al modelo
                response = self.client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=256
                )
                
                latency = time.time() - start_time
                
                # Extraer respuesta
                model_answer = response.choices[0].message.content.strip()
                tokens_generated = response.usage.completion_tokens if response.usage else len(model_answer.split())
                
                # Evaluar con métricas
                result = self.evaluator.evaluate_single(
                    example_id=example.id,
                    question=example.question,
                    context=example.context or "",
                    reference_answer=example.answer,
                    model_answer=model_answer,
                    model_name=model_id,
                    temperature=temperature,
                    latency=latency,
                    tokens_generated=tokens_generated
                )
                
                return result
                
            except Exception as e:
                print(f"Error with {model_id} on example {example.id}: {e}")
                return None
    
    def _build_prompt(self, example: DatasetExample) -> str:
        """Construye el prompt para un ejemplo"""
        
        # Para preguntas de opción múltiple
        if example.choices:
            prompt = f"{example.question}\n\nChoices:\n"
            for i, choice in enumerate(example.choices):
                prompt += f"{chr(65+i)}. {choice}\n"
            prompt += "\nAnswer with only the letter of the correct choice."
        
        # Para preguntas con contexto
        elif example.context:
            prompt = f"Context: {example.context}\n\nQuestion: {example.question}\n\nAnswer:"
        
        # Para preguntas simples
        else:
            prompt = f"Question: {example.question}\n\nAnswer:"
        
        return prompt


# ═══════════════════════════════════════════════════════════════════════════
# SISTEMA DE EVALUACIÓN COMPLETA
# ═══════════════════════════════════════════════════════════════════════════

class CompactadorDirectEvaluator:
    """Sistema completo de evaluación directa"""
    
    def __init__(self, api_key: str):
        self.loader = DatasetLoader()
        self.evaluator = DirectEvaluator(api_key)
        
    def evaluate_model_pair(self,
                          base_model_id: str,
                          slim_model_id: str,
                          datasets: List[str],
                          temperature: float = 0.7,
                          examples_per_dataset: int = 100,
                          output_dir: str = "direct_eval_results") -> Dict[str, Any]:
        """Evalúa un par de modelos en múltiples datasets"""
        
        # Crear directorio de salida
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_results = {
            "base": [],
            "slim": [],
            "comparisons": []
        }
        
        # Evaluar cada dataset
        for dataset_name in datasets:
            print(f"\n{'='*60}")
            print(f"Evaluando dataset: {dataset_name}")
            print(f"{'='*60}")
            
            try:
                # Cargar ejemplos
                examples = self.loader.load_dataset(dataset_name, limit=examples_per_dataset)
                print(f"Cargados {len(examples)} ejemplos")
                
                # Evaluar modelo base
                print(f"\nEvaluando modelo base: {base_model_id}")
                base_results, base_metrics = self.evaluator.evaluate_model_on_dataset(
                    base_model_id, examples, temperature
                )
                all_results["base"].append(base_metrics)
                
                # Evaluar modelo slim
                print(f"\nEvaluando modelo slim: {slim_model_id}")
                slim_results, slim_metrics = self.evaluator.evaluate_model_on_dataset(
                    slim_model_id, examples, temperature
                )
                all_results["slim"].append(slim_metrics)
                
                # Comparar resultados
                comparison = self._compare_metrics(base_metrics, slim_metrics, dataset_name)
                all_results["comparisons"].append(comparison)
                
                # Guardar resultados detallados
                self._save_dataset_results(
                    dataset_name, base_results, slim_results, 
                    base_metrics, slim_metrics, output_path
                )
                
                # Mostrar resumen
                self._print_dataset_summary(dataset_name, base_metrics, slim_metrics)
                
            except Exception as e:
                print(f"Error evaluando {dataset_name}: {e}")
                continue
        
        # Generar reporte final
        self._generate_final_report(all_results, output_path, base_model_id, slim_model_id)
        
        return all_results
    
    def _compare_metrics(self, base_metrics: DatasetMetrics, 
                        slim_metrics: DatasetMetrics,
                        dataset_name: str) -> Dict[str, Any]:
        """Compara métricas entre base y slim"""
        
        return {
            "dataset": dataset_name,
            "accuracy_diff": slim_metrics.exact_match_avg - base_metrics.exact_match_avg,
            "f1_diff": slim_metrics.f1_avg - base_metrics.f1_avg,
            "rouge_diff": slim_metrics.rouge_l_avg - base_metrics.rouge_l_avg,
            "hallucination_diff": slim_metrics.hallucination_rate - base_metrics.hallucination_rate,
            "latency_improvement": (base_metrics.avg_latency - slim_metrics.avg_latency) / base_metrics.avg_latency * 100,
            "tokens_per_second_improvement": (slim_metrics.tokens_per_second - base_metrics.tokens_per_second) / base_metrics.tokens_per_second * 100
        }
    
    def _save_dataset_results(self, dataset_name: str,
                            base_results: List[EvaluationResult],
                            slim_results: List[EvaluationResult],
                            base_metrics: DatasetMetrics,
                            slim_metrics: DatasetMetrics,
                            output_path: Path):
        """Guarda resultados de un dataset"""
        
        # Crear subdirectorio para el dataset
        dataset_dir = output_path / dataset_name
        dataset_dir.mkdir(exist_ok=True)
        
        # Guardar resultados detallados
        base_df = pd.DataFrame([asdict(r) for r in base_results])
        slim_df = pd.DataFrame([asdict(r) for r in slim_results])
        
        base_df.to_csv(dataset_dir / "base_results.csv", index=False)
        slim_df.to_csv(dataset_dir / "slim_results.csv", index=False)
        
        # Guardar métricas
        with open(dataset_dir / "metrics_summary.json", "w") as f:
            json.dump({
                "base": asdict(base_metrics),
                "slim": asdict(slim_metrics),
                "comparison": self._compare_metrics(base_metrics, slim_metrics, dataset_name)
            }, f, indent=2)
    
    def _print_dataset_summary(self, dataset_name: str,
                             base_metrics: DatasetMetrics,
                             slim_metrics: DatasetMetrics):
        """Imprime resumen de un dataset"""
        
        print(f"\n📊 Resumen {dataset_name}:")
        print(f"{'Métrica':<20} {'Base':>10} {'Slim':>10} {'Diff':>10}")
        print("-" * 52)
        
        metrics = [
            ("Exact Match", base_metrics.exact_match_avg, slim_metrics.exact_match_avg),
            ("F1 Score", base_metrics.f1_avg, slim_metrics.f1_avg),
            ("ROUGE-L", base_metrics.rouge_l_avg, slim_metrics.rouge_l_avg),
            ("Hallucination Rate", base_metrics.hallucination_rate, slim_metrics.hallucination_rate),
            ("Avg Latency (s)", base_metrics.avg_latency, slim_metrics.avg_latency),
            ("Tokens/sec", base_metrics.tokens_per_second, slim_metrics.tokens_per_second)
        ]
        
        for name, base_val, slim_val in metrics:
            diff = slim_val - base_val
            diff_pct = (diff / base_val * 100) if base_val != 0 else 0
            
            # Color coding
            if "Hallucination" in name or "Latency" in name:
                # Lower is better
                color = "🟢" if diff <= 0 else "🔴"
            else:
                # Higher is better
                color = "🟢" if diff >= 0 else "🔴"
            
            print(f"{name:<20} {base_val:>10.3f} {slim_val:>10.3f} {diff_pct:>9.1f}% {color}")
    
    def _generate_final_report(self, all_results: Dict[str, Any], output_path: Path, base_model: str, slim_model: str):
        """Genera reporte final consolidado"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_path / f"final_report_{timestamp}_{base_model}_{slim_model}.txt"
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("COMPACTADORAI - EVALUACIÓN DIRECTA\n")
            f.write("="*60 + "\n\n")
            f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Resumen global
            if all_results["comparisons"]:
                f.write("RESUMEN GLOBAL\n")
                f.write("-"*40 + "\n\n")
                
                # Calcular promedios
                avg_accuracy_diff = np.mean([c["accuracy_diff"] for c in all_results["comparisons"]])
                avg_f1_diff = np.mean([c["f1_diff"] for c in all_results["comparisons"]])
                avg_latency_imp = np.mean([c["latency_improvement"] for c in all_results["comparisons"]])
                
                f.write(f"Diferencia promedio Exact Match: {avg_accuracy_diff:.3f}\n")
                f.write(f"Diferencia promedio F1: {avg_f1_diff:.3f}\n")
                f.write(f"Mejora promedio en latencia: {avg_latency_imp:.1f}%\n\n")
                
                # Detalles por dataset
                f.write("RESULTADOS POR DATASET\n")
                f.write("="*60 + "\n\n")
                
                for comp in all_results["comparisons"]:
                    f.write(f"{comp['dataset']}:\n")
                    f.write(f"  Accuracy diff: {comp['accuracy_diff']:.3f}\n")
                    f.write(f"  F1 diff: {comp['f1_diff']:.3f}\n")
                    f.write(f"  Latency improvement: {comp['latency_improvement']:.1f}%\n\n")
        
        print(f"\n✅ Reporte final guardado en: {report_path}")


# ═══════════════════════════════════════════════════════════════════════════
# FUNCIÓN PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

def run_direct_evaluation(api_key: str,
                        base_model: str = "llama-3-1-8b",
                        slim_model: str = "cai-llama-3-1-8b-slim",
                        datasets: Optional[List[str]] = None,
                        temperature: float = 0.7,
                        examples_per_dataset: int = 100):
    """Ejecuta evaluación directa sin lm_eval"""
    
    if datasets is None:
        # Datasets por defecto
        datasets = [
            "arc_challenge",
            "truthfulqa_mc", 
            "gsm8k",
            "hellaswag",
            "winogrande",
            "piqa",
            "boolq",
            "openbookqa"
        ]
    
    print("\n🚀 EVALUACIÓN DIRECTA COMPACTADORAI")
    print("Sistema sin dependencia de lm_eval\n")
    
    evaluator = CompactadorDirectEvaluator(api_key)
    
    results = evaluator.evaluate_model_pair(
        base_model_id=base_model,
        slim_model_id=slim_model,
        datasets=datasets,
        temperature=temperature,
        examples_per_dataset=examples_per_dataset
    )
    
    return results


# Ejemplo de uso
if __name__ == "__main__":
    # Configuración
    API_KEY = os.getenv("COMPACTIF_API_KEY", "d8fe9613-30d9-4c9b-bc31-b1e2398e9d67")
    
    # Ejecutar evaluación rápida
    results = run_direct_evaluation(
        api_key=API_KEY,
        datasets=["arc_challenge", "boolq", "piqa"],  # Solo 3 datasets para prueba
        examples_per_dataset=50  # Solo 50 ejemplos por dataset
    )