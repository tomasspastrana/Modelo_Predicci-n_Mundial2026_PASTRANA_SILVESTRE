"""CLI para ejecutar el pipeline del modelo Mundial 2026.

Uso:
    python main.py scrape      # Fase 1a: descarga eloratings.net -> data/raw/
    python main.py etl         # Fase 1b: limpieza -> matches_clean.csv
    python main.py features    # Fase 2: features.csv
    python main.py train       # Fase 3: validación + modelo final
    python main.py simulate    # Fase 4: tabla de probabilidades
    python main.py all         # etl -> features -> train -> simulate
    python main.py simulate --n 50000
"""
from __future__ import annotations

import argparse

from src import etl, features, models, simulation
from src.utils import get_logger, set_seed

logger = get_logger("main")


def cmd_scrape(args: argparse.Namespace) -> None:
    from src import scraper

    scraper.scrape_range(start=args.start, end=args.end)


def cmd_etl(args: argparse.Namespace) -> None:
    etl.run()


def cmd_features(args: argparse.Namespace) -> None:
    features.run()


def cmd_train(args: argparse.Namespace) -> None:
    _, best, _ = models.run()
    logger.info("Entrenamiento completo. Modelo ganador: %s", best)


def cmd_simulate(args: argparse.Namespace) -> None:
    table = simulation.run(n=args.n)
    print("\n=== Probabilidades Mundial 2026 (top 15) ===")
    print(table.head(15).to_string(index=False))


def cmd_all(args: argparse.Namespace) -> None:
    etl.run()
    features.run()
    models.run()
    cmd_simulate(args)


def cmd_predict(args: argparse.Namespace) -> None:
    from src import predict

    res = predict.predict_match(args.home, args.away, neutral=not args.local)
    p = res["probabilities"]
    print(f"\n{res['home_team']} (Elo {res['elo_home']}) vs "
          f"{res['away_team']} (Elo {res['elo_away']})"
          f"{'  [local]' if args.local else '  [neutral]'}")
    print(f"  Goles esperados: {res['expected_goals']['home']} - {res['expected_goals']['away']}")
    print(f"  Gana {res['home_team']}: {p['home_win']*100:.1f}%")
    print(f"  Empate:        {p['draw']*100:.1f}%")
    print(f"  Gana {res['away_team']}: {p['away_win']*100:.1f}%")
    print("  Marcadores probables:", end=" ")
    print(", ".join(f"{s['home']}-{s['away']} ({s['prob']*100:.0f}%)"
                    for s in res["top_scorelines"][:3]))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)


def cmd_fixture(args: argparse.Namespace) -> None:
    from src import fixture

    if args.score:
        df = fixture.score()
        played = df[df["real_resultado"] != ""]
        print(f"\nPartidos cargados: {len(played)}/72")
        if len(played):
            print(played[["grupo", "local", "visitante", "pred_marcador",
                          "real_local", "real_visitante", "acierto_1x2"]].to_string(index=False))
    else:
        df = fixture.generate()
        print(f"\nFixture de grupos generado: {len(df)} partidos")
        print(df[["jornada", "grupo", "local", "visitante", "favorito",
                  "p_local", "p_empate", "p_visitante", "pred_marcador"]].head(12).to_string(index=False))
        print(f"\nCSV completo en: data/processed/fixture_predictions.csv")
        print("Cargá real_local y real_visitante a mano y corré: python main.py fixture --score")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Modelo predictivo Mundial 2026")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="Descargar datos de eloratings.net")
    p_scrape.add_argument("--start", type=int, default=1990)
    p_scrape.add_argument("--end", type=int, default=2025)
    p_scrape.set_defaults(func=cmd_scrape)

    sub.add_parser("etl", help="Limpieza Fase 1").set_defaults(func=cmd_etl)
    sub.add_parser("features", help="Feature engineering Fase 2").set_defaults(
        func=cmd_features
    )
    sub.add_parser("train", help="Validación y entrenamiento Fase 3").set_defaults(
        func=cmd_train
    )

    p_sim = sub.add_parser("simulate", help="Monte Carlo Fase 4")
    p_sim.add_argument("--n", type=int, default=10_000, help="Número de simulaciones")
    p_sim.set_defaults(func=cmd_simulate)

    p_all = sub.add_parser("all", help="Pipeline completo etl->features->train->simulate")
    p_all.add_argument("--n", type=int, default=10_000)
    p_all.set_defaults(func=cmd_all)

    p_pred = sub.add_parser("predict", help="Predecir un partido individual")
    p_pred.add_argument("home", help="Primer equipo")
    p_pred.add_argument("away", help="Segundo equipo")
    p_pred.add_argument("--local", action="store_true", help="El primer equipo juega de local (no neutral)")
    p_pred.set_defaults(func=cmd_predict)

    p_serve = sub.add_parser("serve", help="Levantar la API FastAPI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_fix = sub.add_parser("fixture", help="Generar fixture de grupos con predicciones")
    p_fix.add_argument("--score", action="store_true", help="Recalcular aciertos con resultados reales")
    p_fix.set_defaults(func=cmd_fixture)

    return parser


def main() -> None:
    set_seed()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
