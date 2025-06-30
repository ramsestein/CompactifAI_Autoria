"""
Script para probar la configuración de lm-eval con CompactifAI
Ejecuta una evaluación mínima para verificar que todo funciona
"""

import os
import subprocess
import json
import shutil
from pathlib import Path
from rich import print as rprint

# Configurar credenciales
os.environ["COMPACTIF_API_KEY"] = os.getenv("COMPACTIF_API_KEY", "d8fe9613-30d9-4c9b-bc31-b1e2398e9d67")
os.environ["OPENAI_API_KEY"] = os.getenv("COMPACTIF_API_KEY", "d8fe9613-30d9-4c9b-bc31-b1e2398e9d67")
os.environ["OPENAI_API_BASE"] = "https://api.compactif.ai/v1"


def run_test_evaluation(model_id: str = "llama-3-1-8b"):
    """Ejecuta una evaluación de prueba mínima"""
    
    rprint(f"\n[cyan]Probando evaluación con modelo: {model_id}[/cyan]\n")
    
    # Directorio temporal para resultados
    test_dir = Path("test_lmeval_output")
    test_dir.mkdir(exist_ok=True)
    
    # Comando de prueba con configuración mínima
    cmd = [
        "lm_eval",
        "--model", "openai-chat-completions",
        "--model_args", f"model={model_id},temperature=0.7,max_tokens=10",
        "--tasks", "arc_easy",  # Dataset pequeño y rápido
        "--num_fewshot", "0",    # Sin few-shot para prueba rápida
        "--batch_size", "1",
        "--limit", "5",          # Solo 5 ejemplos
        "--output_path", str(test_dir)
    ]
    
    # Configurar entorno
    env = os.environ.copy()
    
    rprint("📋 Comando a ejecutar:")
    rprint(f"[dim]{' '.join(cmd)}[/dim]\n")
    
    rprint("🔑 Variables de entorno:")
    rprint(f"   OPENAI_API_KEY: {'*' * 20}...{env.get('OPENAI_API_KEY', '')[-4:]}")
    rprint(f"   OPENAI_API_BASE: {env.get('OPENAI_API_BASE', '')}\n")
    
    try:
        rprint("⏳ Ejecutando evaluación de prueba...")
        
        # Ejecutar comando
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=120  # 2 minutos máximo para la prueba
        )
        
        if result.returncode == 0:
            rprint("[green]✅ Comando ejecutado exitosamente![/green]\n")
            
            # Buscar archivo de resultados
            json_files = list(test_dir.glob("**/*.json"))
            if json_files:
                results_file = json_files[0]
                rprint(f"📄 Archivo de resultados: {results_file}")
                
                # Leer y mostrar resultados
                with open(results_file, 'r') as f:
                    data = json.load(f)
                
                # Mostrar resumen
                if "results" in data:
                    for task, metrics in data["results"].items():
                        rprint(f"\n📊 Resultados para {task}:")
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                rprint(f"   {key}: {value:.4f}")
                
                return True
            else:
                rprint("[yellow]⚠️ No se encontró archivo de resultados[/yellow]")
                return False
                
        else:
            rprint(f"[red]❌ Error al ejecutar comando (código: {result.returncode})[/red]\n")
            
            # Mostrar errores
            if result.stderr:
                rprint("[red]Errores:[/red]")
                error_lines = result.stderr.strip().split('\n')
                for line in error_lines[-10:]:  # Últimas 10 líneas
                    rprint(f"   {line}")
            
            # Diagnóstico común
            if "401" in result.stderr or "Unauthorized" in result.stderr:
                rprint("\n[yellow]💡 Problema de autenticación. Verifica tu API key.[/yellow]")
            elif "model" in result.stderr.lower():
                rprint("\n[yellow]💡 El modelo especificado puede no estar disponible.[/yellow]")
            elif "connection" in result.stderr.lower():
                rprint("\n[yellow]💡 Problema de conexión. Verifica tu conexión a internet.[/yellow]")
            
            return False
            
    except subprocess.TimeoutExpired:
        rprint("[red]❌ Timeout: La evaluación tardó demasiado[/red]")
        return False
    except Exception as e:
        rprint(f"[red]❌ Error inesperado: {e}[/red]")
        return False
    finally:
        # Limpiar directorio de prueba
        if test_dir.exists():
            shutil.rmtree(test_dir)
            rprint("\n[dim]🧹 Directorio de prueba limpiado[/dim]")


def test_api_connection():
    """Prueba la conexión directa a la API"""
    import requests
    
    rprint("\n[cyan]Probando conexión directa a CompactifAI API...[/cyan]\n")
    
    headers = {
        "Authorization": f"Bearer {os.environ.get('COMPACTIF_API_KEY', '')}",
        "Content-Type": "application/json"
    }
    
    try:
        # Probar endpoint de modelos
        response = requests.get(
            "https://api.compactif.ai/v1/models",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            rprint("[green]✅ Conexión exitosa a CompactifAI[/green]")
            
            # Mostrar modelos disponibles
            data = response.json()
            models = data.get("data", [])
            
            rprint(f"\n📋 Modelos disponibles: {len(models)}")
            
            # Buscar modelos Llama
            llama_models = [m for m in models if "llama" in m.get("id", "").lower()]
            if llama_models:
                rprint("\n🦙 Modelos Llama encontrados:")
                for model in llama_models[:5]:  # Mostrar máximo 5
                    rprint(f"   - {model.get('id')}")
            
            return True
        else:
            rprint(f"[red]❌ Error de API: {response.status_code}[/red]")
            rprint(f"   {response.text[:200]}...")
            return False
            
    except Exception as e:
        rprint(f"[red]❌ Error de conexión: {e}[/red]")
        return False


def main():
    rprint("\n[bold cyan]Test de Configuración lm-eval + CompactifAI[/bold cyan]")
    rprint("=" * 50)
    
    # 1. Verificar que lm-eval esté instalado
    rprint("\n1️⃣ Verificando instalación de lm-eval...")
    try:
        subprocess.run(["lm_eval", "--help"], capture_output=True, check=True)
        rprint("[green]✅ lm-eval está instalado[/green]")
    except:
        rprint("[red]❌ lm-eval no está instalado[/red]")
        rprint("   Instala con: pip install lm-eval")
        return
    
    # 2. Probar conexión a API
    if not test_api_connection():
        rprint("\n[yellow]⚠️ No se pudo conectar a la API. Verifica tu API key.[/yellow]")
        return
    
    # 3. Ejecutar evaluación de prueba
    rprint("\n2️⃣ Ejecutando evaluación de prueba...")
    
    # Probar con el modelo más pequeño disponible
    models_to_try = [
        "llama-3-1-8b",
        "cai-llama-3-1-8b-slim",
        "gpt-3.5-turbo"  # Fallback si los otros no funcionan
    ]
    
    success = False
    for model in models_to_try:
        if run_test_evaluation(model):
            success = True
            break
        else:
            rprint(f"\n[yellow]Intentando con otro modelo...[/yellow]\n")
    
    if success:
        rprint("\n[bold green]✅ ¡Configuración verificada exitosamente![/bold green]")
        rprint("\nPuedes ejecutar la evaluación completa con:")
        rprint("  python main.py")
    else:
        rprint("\n[bold red]❌ No se pudo completar la prueba[/bold red]")
        rprint("\nPosibles soluciones:")
        rprint("1. Verifica tu API key de CompactifAI")
        rprint("2. Asegúrate de tener conexión a internet")
        rprint("3. Ejecuta: python diagnose_lmeval.py")


if __name__ == "__main__":
    main()