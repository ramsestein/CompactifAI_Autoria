"""
Script de troubleshooting para CompactadorAI Evaluation Suite
Diagnostica y sugiere soluciones para problemas comunes
"""

import os
import sys
import subprocess
import json
import platform
from datetime import datetime
from pathlib import Path
from rich import print as rprint
from rich.console import Console
from rich.table import Table

console = Console()


def check_python_version():
    """Verifica la versión de Python"""
    version = sys.version_info
    min_version = (3, 8)
    
    if version >= min_version:
        return True, f"{version.major}.{version.minor}.{version.micro}"
    else:
        return False, f"{version.major}.{version.minor}.{version.micro}"


def check_pip_packages():
    """Verifica paquetes instalados"""
    required = {
        "openai": "openai",
        "pandas": "pandas",
        "numpy": "numpy",
        "rich": "rich",
        "lm-eval": "lm_eval",
        "requests": "requests",
        "openpyxl": "openpyxl"
    }
    
    installed = {}
    missing = []
    
    for display_name, import_name in required.items():
        try:
            # Intentar importar
            if import_name == "lm_eval":
                # Caso especial para lm-eval
                result = subprocess.run(
                    ["lm_eval", "--help"],
                    capture_output=True
                )
                if result.returncode == 0:
                    installed[display_name] = "CLI disponible"
                else:
                    missing.append(display_name)
            else:
                module = __import__(import_name)
                version = getattr(module, "__version__", "unknown")
                installed[display_name] = version
        except:
            missing.append(display_name)
    
    return installed, missing


def check_environment_variables():
    """Verifica variables de entorno"""
    env_vars = {
        "COMPACTIF_API_KEY": os.getenv("COMPACTIF_API_KEY", ""),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OPENAI_API_BASE": os.getenv("OPENAI_API_BASE", ""),
        "DEBUG": os.getenv("DEBUG", "false"),
        "NO_MULTIPROCESSING": os.getenv("NO_MULTIPROCESSING", "false"),
        "LMEVAL_SIMPLE": os.getenv("LMEVAL_SIMPLE", "false")
    }
    
    configured = {}
    missing = []
    
    for var, value in env_vars.items():
        if var.endswith("_KEY") and value:
            # Ocultar parcialmente las API keys
            configured[var] = f"***{value[-4:]}"
        elif value:
            configured[var] = value
        elif var.endswith("_KEY"):
            missing.append(var)
    
    return configured, missing


def test_lmeval_command():
    """Prueba diferentes configuraciones de lm-eval"""
    configs = [
        {
            "name": "Completo",
            "args": ["--verbosity", "INFO", "--limit", "1"]
        },
        {
            "name": "Simple",
            "args": ["--limit", "1"]
        },
        {
            "name": "Mínimo",
            "args": []
        }
    ]
    
    results = []
    
    for config in configs:
        cmd = [
            "lm_eval",
            "--model", "dummy",
            "--tasks", "arc_easy",
            "--num_fewshot", "0",
            "--batch_size", "1"
        ] + config["args"]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                results.append((config["name"], "✅ Funciona", ""))
            else:
                error = result.stderr.split('\n')[0] if result.stderr else "Error desconocido"
                results.append((config["name"], "❌ Falla", error[:50]))
        except Exception as e:
            results.append((config["name"], "❌ Error", str(e)[:50]))
    
    return results


def test_api_connection():
    """Prueba la conexión a CompactifAI"""
    import requests
    
    api_key = os.getenv("COMPACTIF_API_KEY", "")
    if not api_key:
        return False, "API key no configurada"
    
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.get(
            "https://api.compactif.ai/v1/models",
            headers=headers,
            timeout=5
        )
        
        if response.status_code == 200:
            data = response.json()
            models_count = len(data.get("data", []))
            return True, f"{models_count} modelos disponibles"
        else:
            return False, f"HTTP {response.status_code}"
    except Exception as e:
        return False, str(e)[:50]


def generate_report():
    """Genera reporte completo de diagnóstico"""
    console.print("\n[bold cyan]CompactadorAI Troubleshooting Report[/bold cyan]\n")
    
    # 1. Sistema
    console.print("[yellow]1. Información del Sistema:[/yellow]")
    table = Table(show_header=False)
    table.add_column("Propiedad", style="cyan")
    table.add_column("Valor")
    
    table.add_row("Sistema Operativo", platform.system())
    table.add_row("Versión OS", platform.version()[:50])
    table.add_row("Arquitectura", platform.machine())
    
    py_ok, py_version = check_python_version()
    table.add_row(
        "Python", 
        f"{py_version} {'✅' if py_ok else '❌ (requiere 3.8+)'}"
    )
    
    console.print(table)
    
    # 2. Paquetes
    console.print("\n[yellow]2. Paquetes Python:[/yellow]")
    installed, missing = check_pip_packages()
    
    if installed:
        pkg_table = Table()
        pkg_table.add_column("Paquete", style="cyan")
        pkg_table.add_column("Versión")
        
        for pkg, version in installed.items():
            pkg_table.add_row(pkg, version)
        
        console.print(pkg_table)
    
    if missing:
        console.print(f"\n[red]Paquetes faltantes: {', '.join(missing)}[/red]")
        console.print("Instalar con: pip install " + " ".join(missing))
    
    # 3. Variables de entorno
    console.print("\n[yellow]3. Variables de Entorno:[/yellow]")
    configured, missing_env = check_environment_variables()
    
    if configured:
        env_table = Table()
        env_table.add_column("Variable", style="cyan")
        env_table.add_column("Valor")
        
        for var, value in configured.items():
            env_table.add_row(var, value)
        
        console.print(env_table)
    
    if missing_env:
        console.print(f"\n[red]Variables faltantes: {', '.join(missing_env)}[/red]")
    
    # 4. lm-eval
    console.print("\n[yellow]4. Configuraciones de lm-eval:[/yellow]")
    lmeval_results = test_lmeval_command()
    
    lm_table = Table()
    lm_table.add_column("Configuración", style="cyan")
    lm_table.add_column("Estado")
    lm_table.add_column("Detalles")
    
    for name, status, details in lmeval_results:
        lm_table.add_row(name, status, details)
    
    console.print(lm_table)
    
    # 5. Conexión API
    console.print("\n[yellow]5. Conexión a CompactifAI:[/yellow]")
    api_ok, api_msg = test_api_connection()
    
    if api_ok:
        console.print(f"[green]✅ Conexión exitosa: {api_msg}[/green]")
    else:
        console.print(f"[red]❌ Error de conexión: {api_msg}[/red]")
    
    # 6. Recomendaciones
    console.print("\n[yellow]6. Recomendaciones:[/yellow]")
    
    recommendations = []
    
    if not py_ok:
        recommendations.append("- Actualizar Python a versión 3.8 o superior")
    
    if missing:
        recommendations.append(f"- Instalar paquetes faltantes: pip install {' '.join(missing)}")
    
    if missing_env:
        if "COMPACTIF_API_KEY" in missing_env:
            recommendations.append("- Configurar COMPACTIF_API_KEY con tu API key")
    
    if not api_ok:
        recommendations.append("- Verificar tu API key de CompactifAI")
        recommendations.append("- Verificar conexión a internet")
    
    # Basado en los resultados de lm-eval
    working_configs = [r[0] for r in lmeval_results if "✅" in r[1]]
    if not working_configs:
        recommendations.append("- Reinstalar lm-eval: pip install --upgrade lm-eval")
    elif "Simple" in working_configs and "Completo" not in working_configs:
        recommendations.append("- Usar modo simple: set LMEVAL_SIMPLE=true")
    
    if recommendations:
        for rec in recommendations:
            console.print(rec)
    else:
        console.print("[green]✅ Todo parece estar configurado correctamente![/green]")
    
    # 7. Comandos sugeridos
    console.print("\n[yellow]7. Próximos pasos:[/yellow]")
    
    if api_ok and working_configs:
        console.print("1. Probar configuración: python test_lmeval_config.py")
        console.print("2. Ejecutar prueba mínima: python run_simple_example.py minimal")
        console.print("3. Ejecutar evaluación completa: python main.py")
    else:
        console.print("1. Resolver los problemas identificados arriba")
        console.print("2. Ejecutar este script nuevamente: python troubleshoot.py")


def quick_fix():
    """Intenta aplicar correcciones automáticas"""
    console.print("\n[yellow]Aplicando correcciones automáticas...[/yellow]\n")
    
    fixes_applied = []
    
    # 1. Instalar paquetes faltantes
    _, missing = check_pip_packages()
    if missing:
        console.print(f"Instalando paquetes faltantes: {', '.join(missing)}")
        for pkg in missing:
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", pkg],
                    check=True,
                    capture_output=True
                )
                fixes_applied.append(f"Instalado {pkg}")
            except:
                console.print(f"[red]No se pudo instalar {pkg}[/red]")
    
    # 2. Descargar recursos NLTK
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        fixes_applied.append("Descargados recursos NLTK")
    except:
        pass
    
    # 3. Crear directorio de resultados
    Path("results").mkdir(exist_ok=True)
    fixes_applied.append("Creado directorio results/")
    
    if fixes_applied:
        console.print("\n[green]Correcciones aplicadas:[/green]")
        for fix in fixes_applied:
            console.print(f"  ✅ {fix}")
    else:
        console.print("[green]No se requieren correcciones automáticas[/green]")


def main():
    """Función principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Troubleshooting para CompactadorAI")
    parser.add_argument("--fix", action="store_true", help="Aplicar correcciones automáticas")
    parser.add_argument("--quick", action="store_true", help="Solo mostrar problemas críticos")
    
    args = parser.parse_args()
    
    if args.fix:
        quick_fix()
    
    generate_report()
    
    # Guardar reporte
    console.print("\n[dim]Reporte guardado en: troubleshooting_report.txt[/dim]")
    
    with open("troubleshooting_report.txt", "w", encoding="utf-8") as f:
        # Capturar la salida para el archivo
        from io import StringIO
        string_io = StringIO()
        temp_console = Console(file=string_io, force_terminal=False)
        
        # Regenerar reporte sin colores para el archivo
        temp_console.print("CompactadorAI Troubleshooting Report")
        temp_console.print("=" * 50)
        temp_console.print(f"Fecha: {datetime.now()}")
        temp_console.print(f"Sistema: {platform.system()} {platform.version()[:30]}")
        
        # Escribir al archivo
        f.write(string_io.getvalue())


if __name__ == "__main__":
    main()