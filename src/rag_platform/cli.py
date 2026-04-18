"""CLI entry point for rag-platform."""

import typer

app = typer.Typer(
    help="rag-platform - production RAG-as-a-Service CLI",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed version."""
    from rag_platform import __version__

    typer.echo(__version__)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes"),
) -> None:
    """Start the RAG API server."""
    import uvicorn

    uvicorn.run(
        "rag_platform.api:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
