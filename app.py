"""Application Streamlit de démonstration pour House Prices."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from model import (
    ID_COLUMN,
    TARGET_COLUMN,
    make_house_record,
    predict_dataframe,
    predict_prices,
    train_model,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAINING_DATA = DATA_DIR / "train.csv"

st.set_page_config(
    page_title="Estimation de prix immobilier",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_model():
    return train_model(TRAINING_DATA)


@st.cache_data(show_spinner=False)
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(TRAINING_DATA, low_memory=False)


def format_dollars(value: float) -> str:
    return f"{value:,.0f} $".replace(",", " ")


def render_explanation(display_mode: str) -> None:
    if display_mode == "Expert":
        st.info(
            "Le modèle est un pipeline scikit-learn : ingénierie de variables "
            "(surfaces totales, âge, salles de bain…), imputation des valeurs "
            "manquantes, encodage one-hot des catégories, puis "
            "HistGradientBoostingRegressor entraîné sur log1p(SalePrice). "
            "Les champs non affichés prennent la médiane ou le mode observé "
            "dans data/train.csv."
        )


def manual_prediction(model, training_data: pd.DataFrame, display_mode: str) -> None:
    options = {
        column: sorted(training_data[column].dropna().astype(str).unique())
        for column in [
            "Neighborhood",
            "MSZoning",
            "BldgType",
            "ExterQual",
            "KitchenQual",
            "CentralAir",
        ]
        if column in training_data.columns
    }

    with st.form("estimation_form"):
        st.subheader("Caractéristiques principales de la maison")
        columns = st.columns(3)
        neighborhood = columns[0].selectbox("Quartier (Neighborhood)", options["Neighborhood"])
        mszoning = columns[1].selectbox("Zone (MSZoning)", options["MSZoning"])
        bldg_type = columns[2].selectbox("Type de bâtiment (BldgType)", options["BldgType"])

        overall_qual = columns[0].slider("Qualité globale (OverallQual)", 1, 10, 6)
        overall_cond = columns[1].slider("État général (OverallCond)", 1, 10, 5)
        year_built = columns[2].slider("Année de construction (YearBuilt)", 1872, 2010, 1975)

        gr_liv_area = columns[0].number_input(
            "Surface habitable (GrLivArea, pi²)", min_value=300, max_value=6000, value=1500, step=50
        )
        total_bsmt = columns[1].number_input(
            "Surface du sous-sol (TotalBsmtSF, pi²)", min_value=0, max_value=6110, value=1000, step=50
        )
        first_floor = columns[2].number_input(
            "Surface du rez-de-chaussée (1stFlrSF, pi²)", min_value=300, max_value=4700, value=1100, step=50
        )

        garage_cars = columns[0].slider("Places de garage (GarageCars)", 0, 4, 2)
        garage_area = columns[1].number_input(
            "Surface du garage (GarageArea, pi²)", min_value=0, max_value=1500, value=500, step=25
        )
        full_bath = columns[2].slider("Salles de bain complètes (FullBath)", 0, 4, 2)

        total_rooms = columns[0].slider("Pièces au-dessus du sol (TotRmsAbvGrd)", 2, 14, 7)
        fireplaces = columns[1].slider("Cheminées (Fireplaces)", 0, 3, 0)
        exter_qual = columns[2].selectbox("Qualité extérieure (ExterQual)", options["ExterQual"], index=2)

        kitchen_qual = columns[0].selectbox("Qualité de la cuisine (KitchenQual)", options["KitchenQual"], index=2)
        central_air = columns[1].selectbox("Climatisation centrale (CentralAir)", options["CentralAir"])

        submitted = st.form_submit_button("Estimer le prix", type="primary", use_container_width=True)

    if not submitted:
        return

    values = {
        "Neighborhood": neighborhood,
        "MSZoning": mszoning,
        "BldgType": bldg_type,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "YearBuilt": year_built,
        "GrLivArea": gr_liv_area,
        "TotalBsmtSF": total_bsmt,
        "1stFlrSF": first_floor,
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "FullBath": full_bath,
        "TotRmsAbvGrd": total_rooms,
        "Fireplaces": fireplaces,
        "ExterQual": exter_qual,
        "KitchenQual": kitchen_qual,
        "CentralAir": central_air,
    }
    house = make_house_record(model, values)
    prediction = float(predict_prices(model, house)[0])

    st.success(f"Prix de vente estimé : **{format_dollars(prediction)}**")
    if display_mode == "Expert":
        st.caption(
            "Estimation produite par le modèle entraîné sur data/train.csv. "
            "Une prédiction est une estimation statistique, pas une expertise immobilière."
        )
        st.dataframe(house.T.rename(columns={0: "Valeur utilisée"}), use_container_width=True)


def batch_prediction(model, display_mode: str) -> None:
    st.subheader("Prédire un fichier de maisons")
    if display_mode == "Simple":
        st.write("Importez test.csv pour obtenir une estimation pour chaque maison.")
    else:
        st.write(
            "Importez un CSV contenant au minimum la colonne Id et les variables "
            "explicatives du concours. Le fichier téléchargé contient Id et SalePrice."
        )

    uploaded_file = st.file_uploader("Fichier CSV", type=["csv"])
    if uploaded_file is None:
        return

    try:
        houses = pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Impossible de lire ce fichier : {error}")
        return

    if houses.empty:
        st.warning("Le fichier ne contient aucune ligne.")
        return

    predictions = predict_dataframe(model, houses)
    st.dataframe(
        predictions.head(100).style.format({TARGET_COLUMN: "{:,.0f}"}),
        hide_index=True,
        use_container_width=True,
    )
    if len(predictions) > 100:
        st.caption(f"Affichage des 100 premières lignes sur {len(predictions):,}.")

    if display_mode == "Expert" and ID_COLUMN not in houses.columns:
        st.warning(
            "La colonne Id est absente : le fichier téléchargé ne contiendra pas "
            "d'identifiant de maison."
        )

    st.download_button(
        "Télécharger les prédictions (CSV)",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name="submission.csv",
        mime="text/csv",
    )


def prediction_page(model, training_data: pd.DataFrame, display_mode: str) -> None:
    st.title("🏠 Estimer le prix d'une maison")
    st.write(
        "Estimez le prix de vente d'une maison à Ames à partir de ses "
        "caractéristiques principales."
    )
    render_explanation(display_mode)
    mode = st.radio(
        "Mode",
        options=("Saisie manuelle", "Prédire un fichier CSV"),
        horizontal=True,
    )
    if mode == "Saisie manuelle":
        manual_prediction(model, training_data, display_mode)
    else:
        batch_prediction(model, display_mode)


def exploration_page(training_data: pd.DataFrame, display_mode: str) -> None:
    st.title("📊 Explorer les données")
    prices = training_data[TARGET_COLUMN]

    columns = st.columns(3)
    columns[0].metric("Maisons d'entraînement", f"{len(training_data):,}".replace(",", " "))
    columns[1].metric("Prix médian", format_dollars(prices.median()))
    columns[2].metric("Prix maximum", format_dollars(prices.max()))

    st.subheader("Distribution du prix de vente")
    histogram, edges = np.histogram(prices, bins=20)
    histogram_table = pd.DataFrame(
        {"Prix de vente ($)": [f"{edges[i]:,.0f}".replace(",", " ") for i in range(len(histogram))],
         "Nombre de maisons": histogram}
    ).set_index("Prix de vente ($)")
    st.bar_chart(histogram_table)

    st.subheader("Prix médian selon la qualité globale")
    quality = (
        training_data.groupby("OverallQual")[TARGET_COLUMN]
        .median()
        .rename("Prix médian ($)")
    )
    st.bar_chart(quality)

    if display_mode == "Expert":
        st.subheader("Quartiers les plus représentés")
        neighborhoods = training_data["Neighborhood"].value_counts().head(15)
        st.bar_chart(neighborhoods)
        st.subheader("Aperçu des données")
        st.dataframe(training_data.head(20), hide_index=True, use_container_width=True)


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choisir une page",
        ("Estimer un bien", "Explorer les données"),
    )
    st.sidebar.divider()
    display_mode = st.sidebar.radio(
        "Niveau de détail",
        options=("Simple", "Expert"),
        help="Simple montre l'essentiel. Expert ajoute les détails méthodologiques.",
    )

    if not TRAINING_DATA.is_file():
        st.error(
            f"Fichier d'entraînement introuvable : {TRAINING_DATA}. "
            "Placez train.csv dans le dossier data/."
        )
        return

    with st.spinner("Chargement des données et du modèle…"):
        model = load_model()
        training_data = load_training_data()

    if page == "Estimer un bien":
        prediction_page(model, training_data, display_mode)
    else:
        exploration_page(training_data, display_mode)


if __name__ == "__main__":
    main()
