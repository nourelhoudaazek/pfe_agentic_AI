"""
explore_json_metadata.py
===========================
Analyse EXHAUSTIVE de tous les fichiers JSON de métadonnées du corpus
C4KC-KiTS, organisés par patient, avec un sondage complet de chaque
champ -- et un RAPPORT PDF détaillé où CHAQUE champ rencontré (pas
seulement les plus importants) est accompagné d'une explication en
langage clair, suivie de toutes ses valeurs réellement observées.


Usage :
    python explore_json_kits.py --root "C:\\chemin\\vers\\Datasets"
"""

import argparse
import json
import re
import sys
from pathlib import Path
from collections import defaultdict, Counter

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from dataset_utils import find_all_fragments

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#f1f5f9")
GREY_LINE = colors.HexColor("#e2e8f0")
SUMMARY_BG = colors.HexColor("#ebf4fb")
INFO_BG = colors.HexColor("#f3ecfb")

FIELD_EXPLANATIONS = {
    "StudyDescription": "Description de l'examen complet : indique combien de phases "
                         "ont ete acquises pour ce patient (ex. 'three_phase__abdomen').",
    "SeriesDescription": "Nom de cette acquisition precise : identifie la phase "
                          "(noncontrast/arterial/late) ou 'Segmentation' pour le masque.",
    "ProtocolName": "Protocole clinique suivi. 'Renal_Donor' = evaluation de donneur "
                     "de rein vivant, ce qui explique l'absence de tumeur annotee.",
    "BodyPart": "Zone anatomique couverte par l'acquisition.",
    "Modality": "Type de modalite d'imagerie (CT = tomodensitometrie).",
    "PatientPosition": "Position du patient lors de l'acquisition (HFS = allonge "
                        "sur le dos tete la premiere ; FFS = pieds en premier).",
    "ImageType": "Classification DICOM du contenu (ORIGINAL/DERIVED, PRIMARY...). "
                  "DERIVED signale un fichier calcule (comme un masque), pas une "
                  "vraie acquisition.",
    "RawImage": "Indique si le fichier est une acquisition brute (True) ou un "
                "resultat derive/calcule comme un masque (False).",
    "SliceThickness": "Epaisseur de chaque tranche du volume (mm). Determine, "
                       "avec la region couverte, le nombre total de coupes.",
    "SpacingBetweenSlices": "Distance entre le centre de deux coupes consecutives (mm) "
                             "-- generalement egale a SliceThickness.",
    "ImageOrientationPatientDICOM": "Six nombres decrivant l'orientation du patient dans "
                                      "l'espace 3D par rapport au scanner (technique, "
                                      "rarement utile directement pour la segmentation).",
    "Manufacturer": "Marque du scanner utilise pour cette acquisition.",
    "ManufacturersModelName": "Modele precis de l'appareil (ex. 'SOMATOM Definition Flash').",
    "DeviceSerialNumber": "Numero de serie de l'appareil -- anonymise (mis a 0) pour "
                           "proteger l'identite de l'hopital d'origine.",
    "SoftwareVersions": "Version du logiciel interne du scanner au moment de l'acquisition.",
    "AcquisitionTime": "Heure exacte de cette acquisition -- permet de mesurer l'ecart "
                        "entre les differentes phases d'un meme patient.",
    "AcquisitionNumber": "Numero d'ordre de cette acquisition dans la seance d'examen.",
    "SeriesNumber": "Numero d'identification de cette serie d'images dans l'examen "
                     "(structure DICOM, distinct de AcquisitionNumber).",
    "ScanOptions": "Options techniques du mode de scan (ex. HELICAL_CT = acquisition "
                    "en helice continue, la plus courante sur les scanners modernes).",
    "ImageComments": "Commentaire libre saisi par le technicien -- souvent redondant "
                      "avec SeriesDescription, parfois plus precis (ex. 'Delayed Phase').",
    "ConvolutionKernel": "Filtre mathematique utilise pour reconstruire l'image a partir "
                          "des mesures brutes -- influence la nettete et le bruit final.",
    "ExposureTime": "Duree d'exposition aux rayons X pour cette acquisition (secondes).",
    "XRayTubeCurrent": "Intensite du courant dans le tube a rayons X (mA) -- plus eleve "
                        "= plus de rayons emis, souvent augmente lors des phases avec "
                        "produit de contraste pour mieux le detecter.",
    "XRayExposure": "Dose totale de rayons X recue par le patient pour cette acquisition.",
    "DeidentificationMethod": "Reference a la norme DICOM PS 3.15 Annexe E suivie pour "
                                "retirer les informations personnelles du patient.",
    "DeidentificationMethodCodeSequence": "Liste detaillee des etapes d'anonymisation "
                                            "appliquees (suppression du nom, des dates, "
                                            "des identifiants de l'appareil...). Bloc "
                                            "administratif, identique sur presque tous "
                                            "les fichiers -- sans interet analytique direct.",
    "ConversionSoftware": "Outil logiciel utilise pour convertir le fichier DICOM "
                           "d'origine vers le format .nii que tu utilises.",
    "ConversionSoftwareVersion": "Version precise de cet outil de conversion.",
    "BidsGuess": "Suggestion automatique de nommage standardise (norme BIDS, courante "
                  "en recherche neuro-imagerie) proposee par l'outil de conversion -- "
                  "purement indicatif, sans impact sur le contenu du fichier.",
     "ProcedureStepDescription": "Description de l'etape de procedure clinique, cote administratif hospitalier -- souvent proche ou "
                                    "redondante avec StudyDescription/ProtocolName, "
                                    "mais issue d'un systeme d'information different.",
}

DEFAULT_EXPLANATION = ("Champ technique de la norme DICOM, sans documentation specifique "
                        "prevue ici -- a verifier au besoin dans la documentation DICOM standard.")



STUDY_DESC_REGIONS = [
    ("chest_abdomen_pelvis", "Thorax + abdomen + bassin"),
    ("chest_abdomen", "Thorax + abdomen"),
    ("abdomen_pelvis", "Abdomen + bassin"),
    ("abdomen", "Abdomen"),
]


def decode_study_description(raw_value: str) -> tuple:
    """Retourne (region_couverte, description_des_phases) pour une valeur StudyDescription."""
    text = raw_value.lower()

    region_text = "région non reconnue"
    for key, label in STUDY_DESC_REGIONS:
        if key in text:
            region_text = label
            break

    parts = text.split("__")
    prefix = parts[0] if len(parts) > 1 else ""
    suffix = parts[-1] if len(parts) > 1 else ""

    if prefix == "two_phase":
        phases_text = "2 phases "
    elif prefix == "three_phase":
        phases_text = "3 phases "
    elif suffix == "w_and_wo":
        phases_text = "2 phases : avec ET sans contraste"
    elif suffix == "w":
        phases_text = "1 phase : avec contraste"
    elif suffix == "wo":
        phases_text = "1 phase : sans contraste"
    else:
        phases_text = "convention non reconnue"

    return region_text, phases_text

PRIORITY_MASK_FIELDS = ["SliceThickness", "SpacingBetweenSlices", "StudyDescription",
                         "ImageType", "RawImage"]
PRIORITY_PHASE_FIELDS = ["SeriesDescription", "StudyDescription", "ProtocolName",
                          "Modality", "Manufacturer", "BodyPart", "PatientPosition",
                          "AcquisitionTime", "ScanOptions", "ImageComments"]


FIELD_MAX_VALUES_SHOWN = {
    "AcquisitionTime": 5,
    "AcquisitionNumber": 5,
    "ProtocolName":5,
    "ImageComments": 5,
    "ConvolutionKernel": 5,
    "ManufacturersModelName": 5,
    "ProcedureStepDescription": 5,
    "SeriesNumber": 5,
    "XRayExposure": 5,
    "XRayTubeCurrent": 5,
    "ExposureTime": 5,
    "SoftwareVersions": 5,


}


def find_all_kits_jsons(root: Path) -> list:
    """Retourne (patient_id, lettre, chemin) pour chaque .json trouve dans C4KC-KiTS."""
    fragments = find_all_fragments(root, "C4KC-KiTS", "C4KC-KiTS", ["C4KC-KiTS"])
    pattern = re.compile(r"^(KiTS-\d+)([a-z]?)\.json$")
    entries = []
    for frag in fragments:
        for f in frag.glob("*.json"):
            m = pattern.match(f.name)
            if not m:
                continue
            patient_id, letter = m.groups()
            entries.append((patient_id, letter, f))
    return entries


def load_json_safe(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as e:
        return {"_erreur_lecture": str(e)}


def value_to_text(value, max_len: int = 55) -> str:
    if isinstance(value, (list, dict)):
        text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    else:
        text = str(value)
    if len(text) > max_len:
        text = text[:max_len - 3] + "..."
    return text


def survey_fields(entries_content: list) -> dict:
    field_counts = defaultdict(Counter)
    field_examples = defaultdict(dict)
    for display_id, content in entries_content:
        for field, raw_value in content.items():
            value_text = value_to_text(raw_value)
            field_counts[field][value_text] += 1
            if value_text not in field_examples[field]:
                field_examples[field][value_text] = display_id
    return {"counts": field_counts, "examples": field_examples}


def ordered_fields(all_fields: list, priority: list) -> list:
    ordered = [f for f in priority if f in all_fields]
    ordered += sorted(f for f in all_fields if f not in priority)
    return ordered


def styled_table(data, col_widths, header_font_size=8.0, body_font_size=7.5):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, 0), header_font_size),
        ("FONTSIZE", (0, 1), (-1, -1), body_font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def add_field_block(story, field, survey, normal_style, small_style, unit_label="occurrences"):
    """Ajoute au rapport : nom du champ + explication + tableau de ses valeurs
    """
    explanation = FIELD_EXPLANATIONS.get(field, DEFAULT_EXPLANATION)
    values = survey["counts"][field]
    story.append(Paragraph(f"<b>{field}</b>  <font size=8 color='#4A5568'>"
                            f"({len(values)} valeur(s) distincte(s))</font>", normal_style))
    story.append(Paragraph(explanation, small_style))

    items = values.most_common()
    max_shown = FIELD_MAX_VALUES_SHOWN.get(field)
    n_omitted = 0
    if max_shown and len(items) > max_shown:
        n_omitted = len(items) - max_shown
        items = items[:max_shown]

    val_data = [["Valeur", f"Nb {unit_label}", "Exemple"]]
    for value_text, count in items:
        example = survey["examples"][field][value_text]
        val_data.append([value_text, str(count), example])
    story.append(styled_table(val_data, [7.5 * cm, 2.5 * cm, 6 * cm]))

    if n_omitted:
        story.append(Paragraph(
            f"<i>Affichage limite a {max_shown} exemples -- {n_omitted} autre(s) valeur(s). </i>",
            small_style))
    story.append(Spacer(1, 9))


def add_study_description_section(story, mask_survey, h2_style, h3_style, normal_style, small_style, info_style):
    """
    Section dediee et approfondie pour StudyDescription 
    """
    story.append(Paragraph("2. Décodage détaillé : StudyDescription", h2_style))
    story.append(Paragraph(
        "Ce champ ne suit pas une liste fixe de valeurs -- il combine deux informations "
        "selon une grammaire précise, illustrée ci-dessous puis appliquée à chaque valeur "
        "réellement présente dans le corpus.", normal_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.1 La grammaire du nommage", h3_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Partie région</b> -- quelle zone du corps est couverte : abdomen / "
        "abdomen_pelvis / chest_abdomen / chest_abdomen_pelvis.<br/>"
        "<b>Partie phases</b> -- deux conventions coexistent, probablement une par "
        "hôpital source (Siemens vs Toshiba observés) :<br/>"
        "&nbsp;&nbsp;• Convention A : préfixe explicite <b>two_phase__</b> ou "
        "<b>three_phase__</b><br/>"
        "&nbsp;&nbsp;• Convention B : suffixe de contraste <b>__w</b> (with, 1 phase), "
        "<b>__wo</b> (without, 1 phase), ou <b>__w_and_wo</b> (les deux, 2 phases)",
        info_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("2.2 Décodage de chaque valeur observée dans le corpus", h3_style))
    if "StudyDescription" not in mask_survey["counts"]:
        story.append(Paragraph("Champ StudyDescription non trouvé dans les fichiers masque.", small_style))
        return

    values = mask_survey["counts"]["StudyDescription"]
    examples = mask_survey["examples"]["StudyDescription"]
    cell_style = ParagraphStyle("CellWrap", fontSize=7, leading=9)
    header_row = [Paragraph(f"<b><font color='white'>{h}</font></b>", cell_style)
                  for h in ["Valeur brute", "Région couverte", "Phases", "Nb patients", "Exemple"]]
    decode_data = [header_row]
    for value_text, count in values.most_common():
        region, phases = decode_study_description(value_text)
        example = examples[value_text]
        decode_data.append([
            Paragraph(value_text, cell_style), Paragraph(region, cell_style),
            Paragraph(phases, cell_style), Paragraph(str(count), cell_style),
            Paragraph(example, cell_style),
        ])
    story.append(styled_table(decode_data, [4.8 * cm, 3.6 * cm, 3.7 * cm, 1.6 * cm, 2.6 * cm],
                               header_font_size=7.5, body_font_size=7))
    story.append(Spacer(1, 6))
    story.append(PageBreak())


def build_pdf_report(by_patient, n_phases_per_patient, mask_survey, phase_survey,
                      n_json_total, n_patients, out_path: Path):
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, spaceAfter=4)
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=colors.HexColor("#4A5568"))
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY,
                               spaceBefore=16, spaceAfter=8)
    h3_style = ParagraphStyle("H3Custom", parent=styles["Heading3"], textColor=NAVY, spaceBefore=10)
    normal = ParagraphStyle("NormalCustom", parent=styles["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("SmallCustom", parent=styles["Normal"], fontSize=8.3, leading=11,
                            textColor=colors.HexColor("#333333"), spaceAfter=4)
    summary_style = ParagraphStyle("Summary", parent=normal, backColor=SUMMARY_BG, borderPadding=8, leading=15)
    info_style = ParagraphStyle("Info", parent=normal, backColor=INFO_BG, borderPadding=8, leading=14)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                             leftMargin=1.4 * cm, rightMargin=1.4 * cm,
                             topMargin=1.4 * cm, bottomMargin=1.4 * cm)
    story = []

    story.append(Paragraph("Rapport d'analyse des métadonnées JSON - Corpus C4KC-KiTS", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"<b>{n_json_total} fichiers JSON</b> trouvés, regroupés en <b>{n_patients} patients</b>.",
        summary_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Comment lire ce rapport :</b> chaque patient a un fichier JSON pour son masque "
        "(sans lettre, ex. KiTS-00001) et un fichier par phase d'image disponible (avec lettre, "
        "ex. KiTS-00001a). Les deux types de fichiers n'ont pas les mêmes champs -- ils sont donc "
        "analysés séparément. <b>Chaque champ rencontré est expliqué</b> avant son tableau de "
        "valeurs, pas seulement les plus importants.", info_style))
    story.append(Spacer(1, 14))

    story.append(Paragraph("1. Distribution du nombre de phases par patient", h2_style))
    dist_data = [["Nombre de phases", "Nombre de patients concernés"]]
    for n_phases, count in sorted(n_phases_per_patient.items()):
        dist_data.append([str(n_phases), str(count)])
    story.append(styled_table(dist_data, [8 * cm, 8 * cm], header_font_size=9, body_font_size=9))
    story.append(PageBreak())

    add_study_description_section(story, mask_survey, h2_style, h3_style, normal, small, info_style)

    mask_fields = ordered_fields(list(mask_survey["counts"].keys()), PRIORITY_MASK_FIELDS)
    story.append(Paragraph(f"3. Fichiers MASQUE -- {len(mask_fields)} champs, tous expliqués", h2_style))
    for field in mask_fields:
        add_field_block(story, field, mask_survey, normal, small, unit_label="patients")
    story.append(PageBreak())

    phase_fields = ordered_fields(list(phase_survey["counts"].keys()), PRIORITY_PHASE_FIELDS)
    story.append(Paragraph(f"4. Fichiers PHASE -- {len(phase_fields)} champs, tous expliqués", h2_style))
    for field in phase_fields:
        add_field_block(story, field, phase_survey, normal, small, unit_label="fichiers")
    doc.build(story)


def main():
    parser = argparse.ArgumentParser(description="Analyse exhaustive des JSON de metadonnees KiTS")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default=None,
                         help="Dossier de sortie (par defaut : 'rapport_json_kits' a cote de ce script)")
    args = parser.parse_args()
    root = Path(args.root)

    if not root.exists():
        print(f"[ERREUR] {root} n'existe pas.")
        return

    out_dir = Path(args.output) if args.output else (SCRIPT_DIR / "rapport_json_kits")
    out_dir.mkdir(exist_ok=True, parents=True)

    print("#" * 74)
    print("#  Analyse exhaustive des JSON de metadonnees -- C4KC-KiTS")
    print("#" * 74)
    print(f"\n  Dossier de sortie : {out_dir.resolve()}")

    entries = find_all_kits_jsons(root)
    print(f"\n  {len(entries)} fichiers JSON trouves au total.")
    if not entries:
        print("  Aucun fichier JSON trouve -- verifie --root.")
        return

    by_patient = defaultdict(dict)
    for patient_id, letter, path in entries:
        content = load_json_safe(path)
        key = "masque" if letter == "" else letter
        by_patient[patient_id][key] = content

    n_patients = len(by_patient)
    print(f"  Regroupes en {n_patients} patients distincts.")

    n_phases_per_patient = Counter()
    for patient_id, files in by_patient.items():
        n_phases = len([k for k in files.keys() if k != "masque"])
        n_phases_per_patient[n_phases] += 1

    print(f"\n  --- Distribution du nombre de phases par patient ---")
    for n_phases, count in sorted(n_phases_per_patient.items()):
        print(f"    {count:4d} patient(s) ont {n_phases} phase(s)")

    mask_entries = [(pid, files["masque"]) for pid, files in by_patient.items() if "masque" in files]
    phase_entries = []
    for pid, files in by_patient.items():
        for letter in ["a", "b", "c"]:
            if letter in files:
                phase_entries.append((f"{pid}{letter}", files[letter]))

    mask_survey = survey_fields(mask_entries)
    phase_survey = survey_fields(phase_entries)

    print(f"\n  {len(mask_survey['counts'])} champs distincts dans les fichiers masque (tous expliques dans le PDF)")
    print(f"  {len(phase_survey['counts'])} champs distincts dans les fichiers phase (tous expliques dans le PDF)")

    all_fields_found = set(mask_survey["counts"].keys()) | set(phase_survey["counts"].keys())
    unknown_fields = sorted(f for f in all_fields_found if f not in FIELD_EXPLANATIONS)
    if unknown_fields:
        print(f"\n  [INFO] {len(unknown_fields)} champ(s) sans explication predefinie "
              f"(explication generique utilisee dans le PDF) : {unknown_fields}")

    pdf_path = out_dir / "rapport_json_kits.pdf"
    build_pdf_report(by_patient, n_phases_per_patient, mask_survey, phase_survey,
                      len(entries), n_patients, pdf_path)

    def counter_to_dict(field_counts):
        return {field: dict(counter.most_common()) for field, counter in field_counts.items()}

    summary = {
        "n_json_total": len(entries),
        "n_patients": n_patients,
        "distribution_n_phases": dict(sorted(n_phases_per_patient.items())),
        "champs_masque": counter_to_dict(mask_survey["counts"]),
        "champs_phase": counter_to_dict(phase_survey["counts"]),
    }
    json_path = out_dir / "synthese_json_kits.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "#" * 74)
    print(f"#  RAPPORT PDF GENERE : {pdf_path.resolve()}")
    print(f"#  Synthese brute (JSON) : {json_path.resolve()}")
    print("#" * 74)


if __name__ == "__main__":
    main()