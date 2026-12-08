import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from etapas import etapa_3_4_pruebas, invitaciones


class TestInvitationsAndStage3Fixes(unittest.TestCase):
    """Verify invitation link path, token persistence, and safe Stage 3 handling."""

    def test_dispatch_invitations_uses_valid_url_and_reuses_pin_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            vac_dir = Path(tmp_dir) / "vacantes"
            evaluations = [
                {
                    "postulacion_id": "post_1",
                    "nombre": "Ana Perez",
                    "correo": "ana@example.com",
                    "veredicto_filtro_1": "aprobado_filtro_1",
                }
            ]
            with patch.object(invitaciones, "VACANCIES_DIR", vac_dir), patch.object(
                invitaciones, "_get_smtp_config", return_value=None
            ):
                first = invitaciones.dispatch_stage2_invitations("vac_1", "Ingeniero", evaluations)
                second = invitaciones.dispatch_stage2_invitations("vac_1", "Ingeniero", evaluations)

            self.assertEqual(len(first), 1)
            self.assertIn("/Etapa_3_4_Pruebas?token=", first[0]["link_evaluacion"])
            self.assertNotIn("/3_Etapa_3_4_Pruebas", first[0]["link_evaluacion"])
            self.assertEqual(first[0]["pin"], second[0]["pin"])
            self.assertEqual(first[0]["token"], second[0]["token"])

    def test_evaluate_stage3_practical_handles_none_diag_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            with patch.object(etapa_3_4_pruebas, "DATA_DIR", data_dir), patch.object(
                etapa_3_4_pruebas, "VACANCIES_DIR", data_dir / "vacantes"
            ):
                result = etapa_3_4_pruebas.evaluate_stage3_practical(
                    vacancy_id="vac_1",
                    postulacion_id="post_1",
                    diag_answer=None,  # type: ignore[arg-type]
                    steps_order=[],
                    elapsed_sec=10.0,
                )
            self.assertEqual(result["puntaje_visual_pasos"], 0.0)


if __name__ == "__main__":
    unittest.main()
