"""
Script de diagnóstico para verificar la instalación de lm-eval
y determinar qué argumentos son soportados
"""

import subprocess
import sys
import os
from rich import print as rprint


def check_lm_eval_installation():
    """Verifica si lm-eval está instalado"""
    try:
        result = subprocess.run(
            ["lm_eval", "--help"],
            capture_output=True,
            text=True
        )
        return result.returncode == 0, result.stdout
    except FileNotFoundError:
        return False, None


def get_lm_eval_version():
    """Intenta obtener la versión de lm-eval"""
    try:
        # Primero intentar con pip show
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", "lm-eval"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if line.startswith('Version:'):
                    return line.split(':')[1].strip()
        
        # Si no funciona, intentar con lm_eval directamente
        result = subprocess.run(
            ["lm_eval", "--version"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip()
        
        return "unknown"
    except:
        return "unknown"


def test_minimal_command():
    """Prueba un comando mínimo de lm-eval"""
    # Primero verificar si lm_eval existe
    try:
        result = subprocess.run(
            ["lm_eval", "--help"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode != 0:
            return False, "lm_eval no está disponible"
    except:
        return False, "lm_eval no encontrado en PATH"
    
    # No intentar ejecutar evaluación real, solo verificar ayuda
    return True, "lm_eval disponible"


def test_openai_model():
    """Prueba si el modelo openai-chat-completions está disponible"""
    # Solo verificar que lm_eval reconozca el modelo, no ejecutar
    cmd = [
        "lm_eval",
        "--help"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5
        )
        
        # Buscar si menciona openai en la ayuda
        if result.returncode == 0 and result.stdout:
            if "openai" in result.stdout.lower():
                return True, "Soporte para OpenAI detectado en ayuda"
            else:
                # Intentar listar modelos si está disponible
                list_cmd = ["lm_eval", "--list_models"]
                try:
                    list_result = subprocess.run(
                        list_cmd,
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if list_result.returncode == 0 and "openai" in list_result.stdout.lower():
                        return True, "Modelo OpenAI encontrado en lista"
                except:
                    pass
                
                return None, "No se pudo verificar soporte para OpenAI"
        else:
            return False, "Error al ejecutar lm_eval"
    except Exception as e:
        return False, str(e)[:50]


def main():
    rprint("\n[bold cyan]Diagnóstico de lm-eval[/bold cyan]\n")
    
    # 1. Verificar instalación
    rprint("1️⃣ Verificando instalación...")
    installed, help_text = check_lm_eval_installation()
    
    if not installed:
        rprint("[red]❌ lm-eval no está instalado o no está en PATH[/red]")
        rprint("\nPara instalar:")
        rprint("  pip install lm-eval")
        return
    
    rprint("[green]✅ lm-eval está instalado[/green]")
    
    # 2. Obtener versión
    version = get_lm_eval_version()
    rprint(f"\n2️⃣ Versión: {version}")
    
    # 3. Verificar argumentos soportados
    rprint("\n3️⃣ Argumentos soportados:")
    
    # Buscar argumentos clave en el help text
    if help_text:
        args_to_check = [
            "--max_concurrency",
            "--max_batch_size",
            "--cache_requests",
            "--verbosity",
            "--log_samples",
            "--output_path",
            "--limit",
            "--model_args"
        ]
        
        for arg in args_to_check:
            if arg in help_text:
                rprint(f"  ✅ {arg}")
            else:
                rprint(f"  ❌ {arg} (no soportado)")
    
    # 4. Test mínimo
    rprint("\n4️⃣ Ejecutando test mínimo...")
    success, error = test_minimal_command()
    if success:
        rprint("[green]✅ Comando básico funciona[/green]")
    else:
        rprint(f"[red]❌ Error en comando básico: {error[:200]}...[/red]")
    
    # 5. Test modelo OpenAI
    rprint("\n5️⃣ Verificando soporte para openai-chat-completions...")
    success, msg = test_openai_model()
    if success == True:
        rprint("[green]✅ Modelo OpenAI soportado[/green]")
    elif success == False:
        rprint(f"[red]❌ Error: {msg[:200]}...[/red]")
    else:
        rprint(f"[yellow]⚠️ {msg}[/yellow]")
        rprint("[dim]Nota: El modelo puede funcionar aunque no se pueda verificar[/dim]")
    
    # 6. Comando recomendado
    rprint("\n6️⃣ Comando recomendado para tu versión:")
    rprint("[cyan]lm_eval \\")
    rprint("  --model openai-chat-completions \\")
    rprint("  --model_args model=<model_id>,temperature=<temp>,max_tokens=<tokens> \\")
    rprint("  --tasks <task1,task2> \\")
    rprint("  --num_fewshot 5 \\")
    rprint("  --batch_size 8 \\")
    rprint("  --output_path <output_dir>")
    rprint("[/cyan]")
    
    # 7. Variables de entorno necesarias
    rprint("\n7️⃣ Variables de entorno necesarias:")
    rprint("  OPENAI_API_KEY=<tu-api-key>")
    rprint("  OPENAI_API_BASE=https://api.compactif.ai/v1")
    
    # Limpiar test output si existe
    import shutil
import platform
    if os.path.exists("./test_output"):
        shutil.rmtree("./test_output")


if __name__ == "__main__":
    main()