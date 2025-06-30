"""
Test simplificado para verificar que lm-eval funciona con CompactifAI
Usa comandos mínimos para máxima compatibilidad
"""

import os
import subprocess
import json
import shutil
from pathlib import Path
from rich import print as rprint


def run_simple_evaluation():
    """Ejecuta la evaluación más simple posible"""
    
    # Configurar credenciales
    api_key = os.getenv("COMPACTIF_API_KEY", "d8fe9613-30d9-4c9b-bc31-b1e2398e9d67")
    
    # Configurar entorno
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_API_BASE"] = "https://api.compactif.ai/v1"
    
    # Directorio de salida
    output_dir = Path("simple_test_output")
    output_dir.mkdir(exist_ok=True)
    
    # Comando más simple posible
    cmd = [
        "lm_eval",
        "--model", "openai-chat-completions",
        "--model_args", "model=llama-3-1-8b",
        "--tasks", "lambada_openai",  # Tarea simple y rápida
        "--num_fewshot", "0",
        "--batch_size", "1",
        "--limit", "5",  # Solo 5 ejemplos
        "--output_path", str(output_dir)
    ]
    
    rprint("\n[cyan]Ejecutando evaluación simple...[/cyan]")
    rprint(f"Comando: {' '.join(cmd)}\n")
    
    try:
        # Ejecutar sin capturar output para ver qué pasa
        result = subprocess.run(
            cmd,
            env=env,
            timeout=300  # 5 minutos
        )
        
        if result.returncode == 0:
            rprint("[green]✅ Evaluación completada![/green]")
            
            # Buscar resultados
            json_files = list(output_dir.glob("**/*.json"))
            if json_files:
                rprint(f"\n📄 Archivos generados: {len(json_files)}")
                for f in json_files:
                    rprint(f"  - {f}")
                return True
            else:
                rprint("[yellow]⚠️ No se encontraron archivos de resultados[/yellow]")
                return False
        else:
            rprint(f"[red]❌ Error: código de salida {result.returncode}[/red]")
            return False
            
    except subprocess.TimeoutExpired:
        rprint("[red]❌ Timeout después de 5 minutos[/red]")
        return False
    except KeyboardInterrupt:
        rprint("\n[yellow]Interrumpido por el usuario[/yellow]")
        return False
    except Exception as e:
        rprint(f"[red]❌ Error: {e}[/red]")
        return False
    finally:
        # Limpiar
        if output_dir.exists():
            shutil.rmtree(output_dir)


def check_lmeval_version():
    """Intenta determinar la versión de lm-eval"""
    try:
        # Intentar con pip show
        result = subprocess.run(
            ["pip", "show", "lm-eval"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if line.startswith('Version:'):
                    return line.split(':')[1].strip()
        
        # Si no funciona, buscar en el help
        result = subprocess.run(
            ["lm_eval", "--help"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            # Buscar patrones de versión en el help
            import re
            version_match = re.search(r'version[:\s]+(\d+\.\d+\.\d+)', result.stdout, re.I)
            if version_match:
                return version_match.group(1)
        
        return "unknown"
    except:
        return "error"


def test_basic_import():
    """Prueba importar lm_eval como módulo Python"""
    try:
        import lm_eval
        rprint("[green]✅ lm_eval se puede importar como módulo Python[/green]")
        
        # Intentar obtener versión
        if hasattr(lm_eval, '__version__'):
            rprint(f"   Versión: {lm_eval.__version__}")
        
        return True
    except ImportError as e:
        rprint(f"[red]❌ No se puede importar lm_eval: {e}[/red]")
        return False


def main():
    rprint("\n[bold cyan]Test Simplificado de lm-eval[/bold cyan]")
    rprint("=" * 50)
    
    # 1. Verificar instalación básica
    rprint("\n1️⃣ Verificando instalación...")
    
    # Verificar comando
    try:
        result = subprocess.run(["lm_eval", "--help"], capture_output=True)
        if result.returncode == 0:
            rprint("[green]✅ Comando lm_eval disponible[/green]")
        else:
            rprint("[red]❌ Comando lm_eval no funciona[/red]")
            return
    except FileNotFoundError:
        rprint("[red]❌ lm_eval no está en PATH[/red]")
        
        # Intentar alternativas
        rprint("\n[yellow]Intentando alternativas...[/yellow]")
        
        # Python -m lm_eval
        try:
            result = subprocess.run(
                ["python", "-m", "lm_eval", "--help"],
                capture_output=True
            )
            if result.returncode == 0:
                rprint("[green]✅ Funciona con: python -m lm_eval[/green]")
                rprint("[dim]Usa este comando en lugar de lm_eval[/dim]")
            else:
                rprint("[red]❌ python -m lm_eval tampoco funciona[/red]")
        except:
            pass
        
        return
    
    # 2. Verificar versión
    rprint("\n2️⃣ Verificando versión...")
    version = check_lmeval_version()
    rprint(f"   Versión detectada: {version}")
    
    # 3. Test de importación
    rprint("\n3️⃣ Verificando importación Python...")
    test_basic_import()
    
    # 4. Preguntar si ejecutar test
    rprint("\n4️⃣ Test de evaluación")
    response = input("¿Ejecutar test de evaluación con CompactifAI? (s/n): ").strip().lower()
    
    if response == 's':
        if run_simple_evaluation():
            rprint("\n[bold green]✅ ¡lm-eval funciona correctamente con CompactifAI![/bold green]")
            rprint("\nPuedes ejecutar evaluaciones completas con:")
            rprint("  python main.py")
        else:
            rprint("\n[bold red]❌ Hubo problemas con la evaluación[/bold red]")
            rprint("\nPosibles soluciones:")
            rprint("1. Verifica tu API key de CompactifAI")
            rprint("2. Verifica tu conexión a internet")
            rprint("3. Intenta actualizar lm-eval: pip install --upgrade lm-eval")
            rprint("4. Revisa los logs arriba para más detalles")
    else:
        rprint("\n[yellow]Test omitido[/yellow]")
        
    # Sugerencias finales
    rprint("\n💡 Consejos:")
    rprint("- Si lm_eval no está en PATH, usa: python -m lm_eval")
    rprint("- Para debug, ejecuta sin capturar output")
    rprint("- Empieza con evaluaciones pequeñas (--limit 5)")
    rprint("- Usa tareas simples como 'lambada_openai' para testing")


if __name__ == "__main__":
    main()