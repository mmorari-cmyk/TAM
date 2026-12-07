import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from etapas.etapa_2_modelo_ml import (
    _score_candidate_against_vacancy,
    _term_in_text,
    classify_stage2_verdict,
    compute_semantic_vectors,
)


class TestStage2VerdictAndFeatures(unittest.TestCase):
    """Verify Stage 2 verdict boundaries, token matching, and fallback vectorization."""

    def test_verdict_high_affinity_low_uncertainty_approved(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.82, uncertainty=0.10, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "aprobado_filtro_1")
        self.assertFalse(unc_high)

    def test_verdict_high_affinity_high_uncertainty_passes_for_validation(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.85, uncertainty=0.28, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "pasa_por_incertidumbre")
        self.assertTrue(unc_high)

    def test_verdict_medium_affinity_high_uncertainty_passes(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.66, uncertainty=0.25, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "pasa_por_incertidumbre")
        self.assertTrue(unc_high)

    def test_verdict_medium_affinity_low_uncertainty_rejected(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.66, uncertainty=0.10, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "descartado_filtro_1")
        self.assertFalse(unc_high)

    def test_verdict_low_affinity_high_uncertainty_rejected(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.40, uncertainty=0.35, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "descartado_filtro_1")
        self.assertTrue(unc_high)

    def test_term_in_text_respects_token_boundaries(self) -> None:
        cv_lower = "experiencia en django, react y c++ con python."
        self.assertFalse(_term_in_text("go", cv_lower))
        self.assertFalse(_term_in_text("c", cv_lower))
        self.assertTrue(_term_in_text("c++", cv_lower))
        self.assertTrue(_term_in_text("python", cv_lower))

    def test_score_candidate_feature_bounds(self) -> None:
        feat, xai = _score_candidate_against_vacancy(
            cv_md="Ingeniero con experiencia en Python, C++ y Docker.",
            sim_global_val=0.75,
            sim_blocks_row=np.array([0.6, 0.8], dtype=np.float32),
            vacancy_terms=["python", "go", "c++", "docker"],
        )
        self.assertEqual(len(feat), 4)
        self.assertTrue(all(0.0 <= val <= 1.0 for val in feat))
        self.assertEqual(xai["terminos_coincidentes"], ["python", "c++", "docker"])
        self.assertEqual(xai["terminos_faltantes"], ["go"])

    def test_compute_semantic_vectors_tfidf_fallback(self) -> None:
        texts = [
            "Ingeniero de sistemas con experiencia en Python y ML",
            "Desarrollador Python con experiencia en modelos de aprendizaje",
            "Contador público especialista en auditoría tributaria",
        ]
        vectors, backend = compute_semantic_vectors(texts, embedder=None, embed_model=None)
        self.assertEqual(vectors.shape[0], 3)
        self.assertGreaterEqual(vectors.shape[1], 2)
        self.assertIn("TF-IDF", backend)


if __name__ == "__main__":
    unittest.main()
