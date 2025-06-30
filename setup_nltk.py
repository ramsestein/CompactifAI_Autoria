"""
Script de configuración para NLTK y diagnóstico del sistema
Soluciona problemas de tokenización y verifica la instalación
"""

import os
import sys
import nltk
from pathlib import Path
from rich import print as rprint
from rich.console import Console

console = Console()


def setup_nltk():
    """Descarga todos los recursos necesarios de NLTK"""
    console.print("\n[cyan]Configurando NLTK...[/cyan]\n")
    
    # Recursos necesarios
    resources = [
        ('punkt', 'Tokenizer Punkt'),
        ('punkt_tab', 'Tokenizer Punkt Tab'),
        ('averaged_perceptron_tagger', 'POS Tagger'),
        ('wordnet', 'WordNet'),
        ('stopwords', 'Stopwords'),
    ]
    
    # Configurar rutas de datos NLTK para Windows
    if sys.platform == 'win32':
        # Agregar rutas adicionales para Windows
        nltk_data_paths = [
            Path.home() / 'nltk_data',
            Path('C:/') / 'nltk_data',
            Path.home() / 'AppData' / 'Roaming' / 'nltk_data',
        ]
        
        for path in nltk_data_paths:
            path = str(path)
            if path not in nltk.data.path:
                nltk.data.path.append(path)
    
    console.print(f"Rutas NLTK configuradas: {nltk.data.path[:3]}...\n")
    
    # Descargar recursos
    for resource, name in resources:
        try:
            console.print(f"Descargando {name}...", end=" ")
            nltk.download(resource, quiet=True)
            console.print("[green]✓[/green]")
        except Exception as e:
            console.print(f"[red]✗ Error: {e}[/red]")
    
    # Intentar descargar específicamente punkt_tab si falla
    try:
        console.print("\nIntentando descarga alternativa de punkt_tab...", end=" ")
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        nltk.download('punkt_tab', quiet=False)
        console.print("[green]✓[/green]")
    except Exception as e:
        console.print(f"[yellow]Advertencia: {e}[/yellow]")
        
        # Solución alternativa: usar punkt regular
        console.print("\nAplicando solución alternativa...")
        try:
            # Crear directorio si no existe
            punkt_tab_dir = Path(nltk.data.path[0]) / 'tokenizers' / 'punkt_tab'
            punkt_tab_dir.mkdir(parents=True, exist_ok=True)
            
            # Copiar archivos de punkt a punkt_tab si es necesario
            punkt_dir = Path(nltk.data.path[0]) / 'tokenizers' / 'punkt'
            if punkt_dir.exists() and not (punkt_tab_dir / 'english.pickle').exists():
                import shutil
                for file in punkt_dir.glob('*'):
                    if file.is_file():
                        shutil.copy2(file, punkt_tab_dir / file.name)
                console.print("[green]✓ Solución alternativa aplicada[/green]")
        except Exception as e2:
            console.print(f"[red]Error en solución alternativa: {e2}[/red]")


def test_nltk():
    """Prueba que NLTK funcione correctamente"""
    console.print("\n[cyan]Probando NLTK...[/cyan]\n")
    
    tests = []
    
    # Test 1: Tokenización básica
    try:
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize("This is a test sentence.")
        tests.append(("Tokenización básica", True, f"{len(tokens)} tokens"))
    except Exception as e:
        tests.append(("Tokenización básica", False, str(e)[:50]))
    
    # Test 2: Tokenización con punkt_tab
    try:
        from nltk.tokenize import PunktSentenceTokenizer
        tokenizer = PunktSentenceTokenizer()
        sentences = tokenizer.tokenize("This is a test. This is another test.")
        tests.append(("Tokenización de oraciones", True, f"{len(sentences)} oraciones"))
    except Exception as e:
        tests.append(("Tokenización de oraciones", False, str(e)[:50]))
    
    # Test 3: Verificar archivos punkt_tab
    try:
        punkt_paths = []
        for path in nltk.data.path:
            punkt_tab_path = Path(path) / 'tokenizers' / 'punkt_tab'
            if punkt_tab_path.exists():
                punkt_paths.append(str(punkt_tab_path))
        
        if punkt_paths:
            tests.append(("Archivos punkt_tab", True, f"Encontrados en {len(punkt_paths)} ubicaciones"))
        else:
            tests.append(("Archivos punkt_tab", False, "No encontrados"))
    except Exception as e:
        tests.append(("Archivos punkt_tab", False, str(e)[:50]))
    
    # Mostrar resultados
    for test_name, success, detail in tests:
        if success:
            console.print(f"✓ {test_name}: [green]{detail}[/green]")
        else:
            console.print(f"✗ {test_name}: [red]{detail}[/red]")
    
    return all(success for _, success, _ in tests)


def fix_evaluation_metrics():
    """Modifica temporalmente evaluation_metrics.py para manejar el error de NLTK"""
    console.print("\n[cyan]Aplicando parche a evaluation_metrics.py...[/cyan]\n")
    
    try:
        # Leer el archivo
        with open("evaluation_metrics.py", "r", encoding="utf-8") as f:
            content = f.read()
        
        # Verificar si ya tiene el parche
        if "nltk.download('punkt', quiet=True)" in content:
            console.print("[yellow]El parche ya está aplicado[/yellow]")
            return
        
        # Agregar parche después de los imports
        patch = """
# Auto-fix para NLTK
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    # Fallback si punkt_tab no está disponible
    import warnings
    warnings.filterwarnings('ignore', category=LookupError)
"""
        
        # Insertar después de "import nltk"
        import_pos = content.find("import nltk")
        if import_pos != -1:
            # Encontrar el final de la línea
            line_end = content.find("\n", import_pos)
            # Insertar el parche
            content = content[:line_end+1] + patch + content[line_end+1:]
            
            # Guardar el archivo parchado
            backup_path = "evaluation_metrics.py.backup"
            with open(backup_path, "w", encoding="utf-8") as f:
                f.write(content)
            
            console.print(f"[green]✓ Parche creado en {backup_path}[/green]")
            console.print("[yellow]Nota: Revisa el archivo antes de reemplazar el original[/yellow]")
        else:
            console.print("[red]No se pudo encontrar 'import nltk' en el archivo[/red]")
            
    except Exception as e:
        console.print(f"[red]Error al aplicar parche: {e}[/red]")


def create_fixed_evaluator():
    """Crea una versión parcheada del evaluador que maneja errores de NLTK"""
    console.print("\n[cyan]Creando evaluador con manejo de errores mejorado...[/cyan]\n")
    
    fixed_code = '''"""
Evaluador de accuracy con manejo robusto de errores NLTK
"""

import warnings
warnings.filterwarnings('ignore', category=LookupError)

class SimpleAccuracyEvaluator:
    """Evaluador simplificado que no depende de NLTK"""
    
    def __init__(self):
        self.use_nltk = False
        try:
            import nltk
            nltk.data.find('tokenizers/punkt')
            from nltk.tokenize import word_tokenize
            self.tokenize = word_tokenize
            self.use_nltk = True
        except:
            # Fallback: tokenización simple sin NLTK
            self.tokenize = lambda text: text.lower().split()
    
    def exact_match(self, prediction: str, reference: str) -> float:
        """Exact match normalizado"""
        pred_normalized = ' '.join(prediction.lower().strip().split())
        ref_normalized = ' '.join(reference.lower().strip().split())
        return float(pred_normalized == ref_normalized)
    
    def f1_score(self, prediction: str, reference: str) -> float:
        """F1 score basado en tokens"""
        pred_tokens = set(self.tokenize(prediction))
        ref_tokens = set(self.tokenize(reference))
        
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        common = pred_tokens & ref_tokens
        if len(common) == 0:
            return 0.0
        
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(ref_tokens)
        
        return 2 * (precision * recall) / (precision + recall)
'''
    
    with open("simple_evaluator.py", "w", encoding="utf-8") as f:
        f.write(fixed_code)
    
    console.print("[green]✓ Creado simple_evaluator.py como alternativa[/green]")


def main():
    """Función principal"""
    console.print("\n[bold cyan]Configuración y Diagnóstico NLTK[/bold cyan]")
    console.print("="*50 + "\n")
    
    # Paso 1: Configurar NLTK
    setup_nltk()
    
    # Paso 2: Probar NLTK
    success = test_nltk()
    
    if success:
        console.print("\n[green]✅ NLTK configurado correctamente[/green]")
    else:
        console.print("\n[yellow]⚠️ Algunos componentes de NLTK no funcionan correctamente[/yellow]")
        
        # Ofrecer soluciones
        console.print("\n[cyan]Aplicando soluciones...[/cyan]")
        
        # Solución 1: Crear evaluador simplificado
        create_fixed_evaluator()
        
        # Solución 2: Ofrecer parche para evaluation_metrics.py
        if console.input("\n¿Crear parche para evaluation_metrics.py? (s/n): ").lower() == 's':
            fix_evaluation_metrics()
    
    # Instrucciones finales
    console.print("\n[cyan]Próximos pasos:[/cyan]")
    console.print("1. Ejecuta este script antes de cada evaluación")
    console.print("2. Si sigues teniendo errores, usa simple_evaluator.py")
    console.print("3. Considera ejecutar con menos workers: --workers 1")
    
    # Test final rápido
    console.print("\n[cyan]Test rápido del tokenizador:[/cyan]")
    try:
        # Intentar importar y usar el tokenizador problemático
        from nltk.tokenize import word_tokenize
        test_text = "This is a test. Does it work?"
        tokens = word_tokenize(test_text)
        console.print(f"[green]✓ Tokenización exitosa: {tokens}[/green]")
    except Exception as e:
        console.print(f"[red]✗ Error en tokenización: {e}[/red]")
        console.print("[yellow]Usa el evaluador simplificado en su lugar[/yellow]")


if __name__ == "__main__":
    main()