# CompactadorAI Direct Evaluation Suite

Sistema de evaluación directa para comparar modelos LLM base vs slim **sin usar lm_eval**.

## 🚀 Ventajas del Sistema Directo

- ✅ **Sin lm_eval**: No más problemas de configuración o compatibilidad
- ✅ **Métricas completas**: Exact match, F1, ROUGE, BLEU, detección de alucinaciones
- ✅ **Datasets populares**: 10+ datasets incluidos de Hugging Face
- ✅ **100% Python**: Todo el código es Python puro, fácil de debuggear

## 📋 Requisitos

- Python 3.8+
- API key de CompactifAI
- Conexión a internet

## 🔧 Instalación

### 1. Clonar o descargar el proyecto

```bash
git clone <repo-url>
cd compactadorai-eval
```

### 2. Crear entorno virtual (recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements_direct.txt
```

### 4. Configurar API key

```bash
# Windows
set COMPACTIF_API_KEY=tu-api-key-aqui

# Linux/Mac
export COMPACTIF_API_KEY=tu-api-key-aqui

# O crear archivo .env
echo "COMPACTIF_API_KEY=tu-api-key-aqui" > .env
```

## 🏃 Uso Rápido

### Prueba Rápida (3 datasets, 20 ejemplos)
```bash
python main_direct.py --quick
```

### Modo Interactivo (menú guiado)
```bash
python main_direct.py --interactive
```

### Evaluación Normal
```bash
# Evaluar categoría de reasoning (4 datasets)
python main_direct.py --model 0 --category reasoning --examples 100

# Evaluar datasets específicos
python main_direct.py --model 0 --datasets arc_challenge gsm8k boolq --examples 50

# Evaluar modelo 70B con más ejemplos
python main_direct.py --model 1 --category all --examples 200
```

## 📊 Datasets Disponibles

### Por Categorías:
- **reasoning**: arc_challenge, piqa, winogrande, hellaswag
- **knowledge**: truthfulqa_mc, openbookqa, mmlu
- **math**: gsm8k
- **language**: boolq, squad_v2
- **all**: Todos los anteriores (10 datasets)

### Descripción de Datasets:
- **ARC Challenge**: Preguntas de ciencia de primaria/secundaria
- **TruthfulQA**: Preguntas diseñadas para detectar respuestas falsas comunes
- **GSM8K**: Problemas matemáticos de primaria
- **HellaSwag**: Completar historias con sentido común
- **Winogrande**: Resolución de pronombres con sentido común
- **PIQA**: Razonamiento físico intuitivo
- **BoolQ**: Preguntas de sí/no basadas en pasajes
- **OpenBookQA**: Preguntas que requieren conocimiento + razonamiento
- **MMLU**: Exámenes de múltiples materias académicas
- **SQuAD v2**: Comprensión de lectura con preguntas sin respuesta

## 📈 Métricas Evaluadas

- **Exact Match**: Coincidencia exacta con la respuesta
- **F1 Score**: Balance entre precisión y recall
- **ROUGE-L**: Similitud de secuencias más largas
- **BLEU**: Calidad de traducción/generación
- **Hallucination Rate**: Tasa de respuestas inventadas
- **Latency**: Tiempo de respuesta
- **Tokens/sec**: Velocidad de generación

## 📁 Estructura de Resultados

```
evaluation_results/
└── Llama_3_1_8B_20240126_143022/
    ├── arc_challenge/
    │   ├── base_results.csv      # Resultados detallados base
    │   ├── slim_results.csv      # Resultados detallados slim
    │   └── metrics_summary.json  # Métricas comparativas
    ├── truthfulqa_mc/
    │   └── ...
    └── final_report_*.txt        # Reporte consolidado
```

## 🔍 Interpretación de Resultados

### En el resumen por dataset:
- **Accuracy Δ**: Diferencia en exact match (objetivo: > -0.05)
- **F1 Δ**: Diferencia en F1 score
- **Latency ↓**: Mejora en latencia (objetivo: > 0%)
- **Veredicto**:
  - ✅ **Óptimo**: Mantiene accuracy Y mejora latencia
  - ⚠️ **Aceptable**: Mantiene accuracy pero sin mejora en latencia
  - ❌ **Revisar**: Degrada accuracy más del 5%

### Colores en métricas:
- 🟢 Verde: Mejora o dentro del umbral aceptable
- 🔴 Rojo: Degradación significativa

## 🛠️ Personalización

### Agregar nuevos datasets:

Edita `direct_evaluation.py` y agrega un método en `DatasetLoader`:

```python
def _load_mi_dataset(self, split: str, limit: Optional[int]) -> List[DatasetExample]:
    from datasets import load_dataset
    
    dataset = load_dataset("org/dataset_name", split=split)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))
    
    examples = []
    for item in dataset:
        examples.append(DatasetExample(
            id=item["id"],
            question=item["question"],
            answer=item["answer"]
        ))
    
    return examples
```

### Cambiar modelos evaluados:

Edita `MODEL_CONFIGS` en `main_direct.py`:

```python
MODEL_CONFIGS = [
    {
        "name": "Mi Modelo",
        "base": "modelo-base-id",
        "slim": "modelo-slim-id"
    }
]
```

## 🐛 Solución de Problemas

### Error de API key:
```bash
# Verificar que esté configurada
echo %COMPACTIF_API_KEY%  # Windows
echo $COMPACTIF_API_KEY   # Linux/Mac
```

### Error de conexión:
- Verificar conexión a internet
- Verificar que la API key sea válida
- Intentar con menos workers: `--workers 1`

### Out of Memory:
- Reducir ejemplos: `--examples 20`
- Reducir workers: `--workers 1`
- Evaluar menos datasets a la vez

### Dataset no se carga:
- Verificar conexión a Hugging Face
- Primera vez puede tardar en descargar
- Cache en `~/.cache/huggingface/`

## 📊 Comparación con Sistema Anterior

| Característica | Sistema con lm_eval | Sistema Directo |
|----------------|-------------------|-----------------|
| Dependencias | Muchas (lm_eval, etc) | Pocas |
| Configuración | Compleja | Simple |
| Debugging | Difícil | Fácil |
| Velocidad | Variable | Optimizada |
| Datasets | 60+ | 10+ (expandible) |
| Métricas | Limitadas por lm_eval | Completas |
| Mantenimiento | Complejo | Simple |

## 🚀 Próximos Pasos

1. **Ejecutar prueba rápida**: `python main_direct.py --quick`
2. **Revisar resultados** en la carpeta generada
3. **Ejecutar evaluación completa** cuando estés listo
4. **Comparar métricas** entre base y slim
5. **Ajustar umbrales** según tus necesidades

## 📝 Notas

- El sistema está optimizado para Windows pero funciona en cualquier OS
- Los datasets se cachean localmente después de la primera descarga
- Puedes interrumpir con Ctrl+C y los resultados parciales se guardan
- Para modo batch sin confirmación: `set NO_CONFIRM=true`

## 🤝 Contribuir

Para agregar features o reportar bugs:
1. Describe el problema/mejora
2. Incluye logs si hay errores
3. Sugiere solución si la tienes

---

**¡Disfruta evaluando sin complicaciones!** 🎉
