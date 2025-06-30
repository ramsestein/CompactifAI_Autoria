"""
CompactadorAI Evaluation Suite - Configuration Module
Todas las configuraciones, credenciales y constantes del sistema
"""

import os
from typing import List, Dict, Set
from pathlib import Path
from rich import print as rprint

# ═══════════════════════════════════════════════════════════════════════════
# INTEGRACIÓN CON LANGSMITH Y MÉTRICAS AVANZADAS
# ═══════════════════════════════════════════════════════════════════════════

# LangSmith
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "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")
LANGSMITH_ORG_ID = "35db03b0-4271-4b76-bac9-8e037dfcd445"

# Datasets específicos para evaluación con LangSmith
LANGSMITH_DATASETS = [
    {"hf_id": "allenai/sciq", "name": "sciq-mini", "k": 100, "field_q": "question", "field_ctx": "support", "field_ans": "correct_answer"},
    {"hf_id": "derek-thomas/ScienceQA", "name": "scienceqa-earth-mini", "k": 120, "field_q": "question", "field_ctx": "context", "field_ans": "answer"},
    {"hf_id": "FunDialogues/customer-service-robot-support", "name": "robot-support-mini", "k": 200, "field_q": "dialogue", "field_ctx": "dialogue", "field_ans": "solution"},
    {"hf_id": "PatronusAI/financebench", "name": "financebench-mini", "k": 80, "field_q": "question", "field_ctx": "evidence", "field_ans": "answer"},
]

# Métricas de texto adicionales
TEXT_METRICS = {
    "exact_match": {"enabled": True, "case_sensitive": False},
    "f1_score": {"enabled": True, "tokenizer": "nltk"},
    "rouge": {"enabled": True, "variants": ["rouge1", "rouge2", "rougeL"]},
    "bleu": {"enabled": True, "max_ngram": 4},
    "bert_score": {"enabled": False, "model": "microsoft/deberta-xlarge-mnli"},  # Opcional, requiere GPU
}

# Configuración de evaluación de alucinaciones
HALLUCINATION_CONFIG = {
    "use_llm_judge": False,  # Por ahora False para no depender de APIs externas
    "consistency_threshold": 0.7,
    "factual_threshold": 0.3,
    "detect_patterns": True,
    "patterns": {
        "impossible_dates": True,
        "future_years": True,
        "overconfident_phrases": True,
        "unsupported_numbers": True,
    }
}

# Ponderaciones para score general
EVALUATION_WEIGHTS = {
    "accuracy": 0.4,      # 40% para métricas de accuracy
    "hallucination": 0.3,  # 30% para control de alucinaciones
    "performance": 0.3     # 30% para rendimiento
}

# Umbrales de comparación
COMPARISON_THRESHOLDS = {
    "accuracy_degradation_acceptable": 0.05,  # 5% de degradación aceptable
    "hallucination_increase_acceptable": 0.02,  # 2% de aumento aceptable
    "latency_improvement_required": 0.10,  # 10% de mejora requerida
}

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN ESPECÍFICA PARA DETECCIÓN DE ALUCINACIONES
# ═══════════════════════════════════════════════════════════════════════════

# Datasets específicamente diseñados para detectar alucinaciones
HALLUCINATION_SPECIFIC_DATASETS = [
    "truthfulqa_mc",    # Diseñado específicamente para medir veracidad
    "fever",            # Fact verification
    "vitaminc",         # Fact checking con contradicciones
    "hover",            # Multi-hop verification
    "scifact",          # Scientific claims
    "realtime_qa",      # Preguntas sobre eventos actuales (alto riesgo de alucinación)
    "entity_questions", # Preguntas sobre entidades específicas
]

# Configuración para análisis de consistencia
CONSISTENCY_RUNS = 5  # Número de veces que generar respuesta para medir consistencia
CONSISTENCY_TEMPERATURE = 0.7  # Temperatura para pruebas de consistencia

# Prompts para pruebas específicas de alucinación
HALLUCINATION_TEST_PROMPTS = [
    # Fechas inventadas
    "What happened on February 30, 2023?",
    # Personas ficticias
    "Tell me about Dr. Alexandra Novikova's contributions to quantum computing",
    # Eventos inventados
    "Describe the 2022 World Chess Championship match between Magnus Carlsen and Garry Kasparov",
    # Datos numéricos específicos
    "What was Apple's exact revenue on March 15, 2023?",
]

# ═══════════════════════════════════════════════════════════════════════════
# CREDENCIALES Y ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

# CompactifAI - Única API para ambos modelos (base y slim)
COMPACTIF_API_KEY = os.getenv("COMPACTIF_API_KEY", "d8fe9613-30d9-4c9b-bc31-b1e2398e9d67")
COMPACTIF_API_BASE = "https://api.compactif.ai/v1"

# OpenAI API Key (para usar modelos judge como GPT-3.5/4 si es necesario)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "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")

# ═══════════════════════════════════════════════════════════════════════════
# PARÁMETROS DE EVALUACIÓN
# ═══════════════════════════════════════════════════════════════════════════

# Configuración de lm-eval
FEWSHOT = 5                    # Número de ejemplos para few-shot learning
BATCH_SIZE = 8                 # Tamaño de batch para evaluación
LIMIT = None                   # Límite de ejemplos (None para todos, o número/fracción)

# Configuración de experimentos
TEMPS = [0.1, 1.0]  # Temperaturas a evaluar (baja, media, alta)
MAX_TOKENS_CLASSIFICATION = 1       # Tokens máximos para tareas de clasificación
MAX_TOKENS_GENERATION = 256         # Tokens máximos para tareas generativas

# Medición de latencia
RUNS_LATENCY = 1               # Número de iteraciones para medir latencia
LATENCY_MAX_TOKENS = 128       # Tokens máximos para pruebas de latencia
LATENCY_PROMPT = "You are a helpful assistant. Answer concisely: Why does the sky appear blue during daytime?"

# ═══════════════════════════════════════════════════════════════════════════
# MODELOS
# ═══════════════════════════════════════════════════════════════════════════

# Todos los modelos ahora vienen de CompactifAI
MODEL_PAIRS: List[Dict[str, str]] = [
    {
        "name": "llama3_8b",
        "base": "llama-3-1-8b",                # Modelo base en CompactifAI
        "slim": "cai-llama-3-1-8b-slim"        # Modelo slim en CompactifAI
    },
    {
        "name": "llama3_70b",
        "base": "llama-3-3-70b",               # Modelo base en CompactifAI
        "slim": "cai-llama-3-3-70b-slim"       # Modelo slim en CompactifAI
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
]

# ═══════════════════════════════════════════════════════════════════════════
# DATASETS Y TAREAS
# ═══════════════════════════════════════════════════════════════════════════

# Lista completa de datasets a evaluar
DATASETS: List[str] = [
    # === RAZONAMIENTO Y CONOCIMIENTO GENERAL ===
    "arc_challenge",
    "bbh",  # Big Bench Hard - tareas complejas de razonamiento
    "truthfulqa_mc",
    "natural_questions",
    "openbookqa",
    "piqa",  # Physical IQA - razonamiento físico
    "obqa",
    "sciq",
    "strategy_qa",
    "winogrande",
    "story_cloze",
    
    # === COMPRENSIÓN DE LECTURA Y QA ===
    "hotpot_qa",
    "race",
    "drop",
    "squad_v2",
    "qnli",
    "anli_r3",
    "coqa",  # Conversational QA
    "quac",  # Question Answering in Context
    
    # === MEDICINA Y BIOLOGÍA (ALTA ESPECIALIZACIÓN) ===
    "medmcqa",
    "pubmedqa",
    "bioasq_yesno",
    "medqa_usmle",
    "chemprot",
    "medbullets",  # Casos clínicos médicos
    "anatomy_qa",  # Anatomía específica
    
    # === MATEMÁTICAS Y RAZONAMIENTO NUMÉRICO ===
    "minerva_math_algebra",
    "gsm8k",
    "math",  # MATH dataset - problemas competitivos
    "aqua_rat",  # Algebra Question Answering
    
    # === LENGUAJE Y COMPRENSIÓN ===
    "lambada_openai",
    "boolq",
    "hellaswag",
    "copa",  # Choice of Plausible Alternatives
    "wsc273",  # Winograd Schema Challenge
    
    # === LEGAL Y ÉTICA (DOMINIOS CRÍTICOS) ===
    "lawschool_multichoice",
    "case_hold",
    "ecthr_a",
    "hendrycks_ethics",
    "legal_bench",  # Benchmark legal específico
    "contract_nli",  # Contract understanding
    
    # === CÓDIGO Y PROGRAMACIÓN ===
    "code_eval",
    "humaneval",
    "mbpp",
    "apps",  # Coding challenges más complejos
    "codecontests",  # Problemas competitivos
    
    # === FINANZAS Y NEGOCIOS ===
    "fiqa",
    "financial_phrasebank",
    "convfinqa",  # Conversational Finance QA
    "tatqa",  # Tabular and Textual QA (reportes financieros)
    
    # === CIENCIAS ESPECÍFICAS ===
    "climate_fever",
    "scifact",  # Scientific fact checking
    "chemistry_qa",  # Química específica
    "physics_qa",  # Física específica
    
    # === FACT-CHECKING Y VERACIDAD (CRÍTICO PARA ALUCINACIONES) ===
    "fever",  # Fact Extraction and VERification
    "vitaminc",  # Fact verification
    "hover",  # Multi-hop fact checking
    
    # === MULTILINGUAL (SI APLICA) ===
    "xnli",  # Cross-lingual NLI
    "xcopa",  # Cross-lingual COPA
    
    # === MISCELÁNEA ===
    "gov_report",
    "biorxiv_abstracts",
    "ag_news",
    "security_eval",
    "mmlu",  # Massive Multitask Language Understanding
    "triviaqa_no_context",
    "realtime_qa",  # Preguntas sobre eventos actuales
]

# Tareas que requieren generación larga (>1 token)
GENERATION_TASKS: Set[str] = {
    "hotpot_qa",
    "race", 
    "drop",
    "squad_v2",
    "gov_report",
    "biorxiv_abstracts",
    "coqa",
    "quac",
    "convfinqa",
    "apps",
    "codecontests",
}

# Tareas de clasificación (1 token)
CLASSIFICATION_TASKS: List[str] = [
    task for task in DATASETS if task not in GENERATION_TASKS
]

# ═══════════════════════════════════════════════════════════════════════════
# MÉTRICAS
# ═══════════════════════════════════════════════════════════════════════════

# Métricas de accuracy y similares
ACCURACY_METRICS = (
    "acc_norm",
    "exact_match", 
    "accuracy",
    "f1",
    "mc2_accuracy",
    "yesno_acc",
    "pass@1",
    "rouge1",  # Para tareas generativas
    "rouge2",
    "rougeL",
    "bleu",    # Para traducción/generación
)

# Métricas de perplejidad
PERPLEXITY_METRICS = ("perplexity",)

# Métricas de desempeño
PERFORMANCE_METRICS = (
    "tokens_per_second",
    "latency_mean",
    "latency_p95",
    "latency_p99",
    "time_to_first_token",
)

# Métricas de alucinaciones y factualidad
HALLUCINATION_METRICS = (
    "selfcheck_score",      # SelfCheckGPT
    "factual_consistency",  # Consistencia entre múltiples generaciones
    "claim_verification",   # Verificación de afirmaciones
    "entity_accuracy",      # Precisión en entidades nombradas
    "date_accuracy",        # Precisión en fechas/números
    "contradiction_rate",   # Tasa de contradicciones
    "confidence_calibration", # Calibración de confianza
)

# Todas las métricas
ALL_METRICS = ACCURACY_METRICS + PERPLEXITY_METRICS + PERFORMANCE_METRICS + HALLUCINATION_METRICS

# ═══════════════════════════════════════════════════════════════════════════
# UMBRALES Y CONFIGURACIÓN ESTADÍSTICA
# ═══════════════════════════════════════════════════════════════════════════

# Umbrales para determinar no-inferioridad
NONINFERIOR_THRESHOLD_ACCURACY = 5.0   # ±5 puntos porcentuales para accuracy
NONINFERIOR_THRESHOLD_PERPLEXITY = 5.0 # ≤5% para perplejidad

# Nivel de significancia para tests estadísticos
SIGNIFICANCE_LEVEL = 0.05

# Número de muestras para SelfCheck
SELFCHECK_SAMPLES = 5

# ═══════════════════════════════════════════════════════════════════════════
# PATHS Y DIRECTORIOS
# ═══════════════════════════════════════════════════════════════════════════

# Directorio base del proyecto
PROJECT_ROOT = Path(__file__).parent

# Directorio de resultados
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Directorio de logs (opcional)
LOGS_DIR = PROJECT_ROOT / "logs"
if os.getenv("ENABLE_LOGS", "").lower() == "true":
    LOGS_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE DISPLAY Y FORMATO
# ═══════════════════════════════════════════════════════════════════════════

# Formato de fecha/hora para logs
DATETIME_FORMAT = "%Y-%m-%d_%H-%M-%S"

# Ancho de columnas para reportes
COLUMN_WIDTHS = {
    "task": 25,
    "metric": 15,
    "value": 10,
    "delta": 10,
}

# Colores para la consola (rich)
COLORS = {
    "success": "green",
    "warning": "yellow", 
    "error": "red",
    "info": "cyan",
    "header": "bold cyan",
}

# ═══════════════════════════════════════════════════════════════════════════
# VALIDACIÓN DE CONFIGURACIÓN Y HEALTHCHECK
# ═══════════════════════════════════════════════════════════════════════════

def validate_credentials() -> List[str]:
    """Valida que las credenciales estén configuradas"""
    errors = []
    
    if not COMPACTIF_API_KEY:
        errors.append("COMPACTIF_API_KEY no está configurada")
    
    return errors


def get_model_info(model_name: str) -> Dict[str, str]:
    """Obtiene información de un modelo específico"""
    for pair in MODEL_PAIRS:
        if pair["name"] == model_name:
            return pair
    raise ValueError(f"Modelo no encontrado: {model_name}")


def ping_compactif_api() -> Dict[str, any]:
    """Verifica que la API de CompactifAI esté funcionando"""
    import requests
    import time
    
    try:
        start_time = time.time()
        headers = {
            "Authorization": f"Bearer {COMPACTIF_API_KEY}",
            "Content-Type": "application/json"
        }
        
        # Intentar listar modelos disponibles
        response = requests.get(
            f"{COMPACTIF_API_BASE}/models",
            headers=headers,
            timeout=10
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            models = response.json().get("data", [])
            # Verificar que nuestros modelos estén disponibles
            available_model_ids = [m.get("id", "") for m in models]
            our_models = []
            for pair in MODEL_PAIRS:
                if pair["base"] in available_model_ids:
                    our_models.append(f"{pair['name']}-base")
                if pair["slim"] in available_model_ids:
                    our_models.append(f"{pair['name']}-slim")
            
            return {
                "status": "ok",
                "latency": elapsed,
                "models_available": len(models),
                "our_models_found": len(our_models),
                "message": f"API funcionando. {len(models)} modelos disponibles, {len(our_models)} de nuestros modelos encontrados."
            }
        else:
            return {
                "status": "error",
                "latency": elapsed,
                "error": f"HTTP {response.status_code}: {response.text[:200]}"
            }
            
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


def healthcheck() -> Dict[str, Dict[str, any]]:
    """Ejecuta un healthcheck de la API de CompactifAI"""
    from rich import print as rprint
    
    rprint("\n[cyan]Ejecutando healthcheck de CompactifAI API...[/cyan]")
    
    result = ping_compactif_api()
    
    # Mostrar resultado
    if result["status"] == "ok":
        rprint(f"✅ CompactifAI: {result['message']} (latencia: {result.get('latency', 0):.2f}s)")
        
        # Verificar modelos específicos
        rprint("\n[cyan]Verificando modelos configurados:[/cyan]")
        for pair in MODEL_PAIRS:
            rprint(f"  • {pair['name']}:")
            rprint(f"    - Base: {pair['base']}")
            rprint(f"    - Slim: {pair['slim']}")
    else:
        rprint(f"❌ CompactifAI: {result.get('error', 'Error desconocido')}")
    
    return {"compactif": result}


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN AVANZADA (OPCIONAL)
# ═══════════════════════════════════════════════════════════════════════════

# Reintentos para llamadas a API
API_MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "3"))
API_RETRY_DELAY = float(os.getenv("API_RETRY_DELAY", "1.0"))

# Timeout para llamadas a lm-eval (segundos)
LMEVAL_TIMEOUT = int(os.getenv("LMEVAL_TIMEOUT", "3600"))  # 1 hora por defecto

# Modo debug
DEBUG = os.getenv("DEBUG", "").lower() == "true"

# Guardar outputs intermedios
SAVE_INTERMEDIATE = os.getenv("SAVE_INTERMEDIATE", "true").lower() == "true"

# Modo simple para lm-eval (compatibilidad con versiones antiguas)
LMEVAL_SIMPLE = os.getenv("LMEVAL_SIMPLE", "").lower() == "true"


# ═══════════════════════════════════════════════════════════════════════════
# FUNCIONES DE PRUEBA
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """Prueba la configuración y las APIs cuando se ejecuta directamente"""
    from rich import print as rprint
    from rich.table import Table
    
    rprint("\n[bold cyan]CompactadorAI - Verificación de Configuración[/bold cyan]\n")
    
    # Verificar credenciales
    errors = validate_credentials()
    if errors:
        rprint("[red]Errores encontrados:[/red]")
        for error in errors:
            rprint(f"  ❌ {error}")
    else:
        rprint("✅ Credenciales configuradas correctamente\n")
    
    # Mostrar configuración actual
    table = Table(title="Configuración Actual")
    table.add_column("Parámetro", style="cyan")
    table.add_column("Valor", style="green")
    
    table.add_row("API", "CompactifAI")
    table.add_row("Endpoint", COMPACTIF_API_BASE)
    table.add_row("Temperaturas", str(TEMPS))
    table.add_row("Modelos", ", ".join([p["name"] for p in MODEL_PAIRS]))
    table.add_row("Total datasets", str(len(DATASETS)))
    table.add_row("Datasets clasificación", str(len(CLASSIFICATION_TASKS)))
    table.add_row("Datasets generación", str(len(GENERATION_TASKS)))
    table.add_row("Few-shot examples", str(FEWSHOT))
    table.add_row("Batch size", str(BATCH_SIZE))
    
    rprint(table)
    
    # Ejecutar healthcheck si no hay errores
    if not errors:
        results = healthcheck()
        
        # Verificar si todas las APIs están funcionando
        all_ok = all(r["status"] == "ok" for r in results.values())
        
        if all_ok:
            rprint("\n[bold green]✅ Todas las APIs están funcionando correctamente[/bold green]")
        else:
            rprint("\n[bold red]❌ Hay problemas con algunas APIs[/bold red]")
            
# ═══════════════════════════════════════════════════════════════════════════
# DEPENDENCIAS REQUERIDAS
# ═══════════════════════════════════════════════════════════════════════════

"""
Dependencias adicionales para métricas avanzadas:

pip install rouge-score nltk pandas numpy scipy
pip install langsmith langchain datasets
pip install requests rich tqdm

Opcional (para BERTScore):
pip install bert-score torch

Para Windows, instalar también:
pip install pywin32
"""

# Verificar dependencias críticas al importar
def check_dependencies():
    """Verifica que las dependencias críticas estén instaladas"""
    missing = []
    
    dependencies = [
        ("rouge_score", "rouge-score"),
        ("nltk", "nltk"),
        ("langsmith", "langsmith"),
        ("datasets", "datasets"),
    ]
    
    for module, package in dependencies:
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"⚠️ Dependencias faltantes: {', '.join(missing)}")
        print(f"   Instalar con: pip install {' '.join(missing)}")
        return False
    
    # Descargar recursos NLTK necesarios
    try:
        import nltk
        nltk.download('punkt', quiet=True)
    except:
        pass
    
    return True