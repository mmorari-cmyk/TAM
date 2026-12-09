import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from etapas import etapa_1_ingesta, etapa_3_4_pruebas, invitaciones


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

    def test_delete_vacancy_removes_linked_and_orphaned_applications(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            vac_dir = data_dir / "vacantes"
            apps_dir = data_dir / "postulaciones"
            index_path = apps_dir / "index.json"

            (vac_dir / "vac_1").mkdir(parents=True)
            (vac_dir / "vac_1" / "vacante.json").write_text('{"vacante_id": "vac_1"}', encoding="utf-8")
            (apps_dir / "post_1").mkdir(parents=True)
            (apps_dir / "post_1" / "perfil.json").write_text('{"vacante_id": "vac_1"}', encoding="utf-8")
            (apps_dir / "post_orphan").mkdir(parents=True)
            (apps_dir / "post_orphan" / "perfil.json").write_text('{"vacante_id": "vac_gone"}', encoding="utf-8")
            etapa_1_ingesta.save_json(
                index_path,
                [
                    {"postulacion_id": "post_1", "vacante_id": "vac_1"},
                    {"postulacion_id": "post_orphan", "vacante_id": "vac_gone"},
                ],
            )

            with patch.object(etapa_1_ingesta, "VACANCIES_DIR", vac_dir), patch.object(
                etapa_1_ingesta, "APPLICATIONS_DIR", apps_dir
            ), patch.object(etapa_1_ingesta, "INDEX_PATH", index_path):
                etapa_1_ingesta.delete_vacancy_and_applications("vac_1")
                remaining = etapa_1_ingesta.load_json_list(index_path)

            self.assertFalse((vac_dir / "vac_1").exists())
            self.assertFalse((apps_dir / "post_1").exists())
            self.assertFalse((apps_dir / "post_orphan").exists())
            self.assertEqual(remaining, [])

    def test_visual_case_payload_rejects_placeholders_and_renders_svg(self):
        placeholder_payload = {
            "titulo": "Falla técnica",
            "n1": "etapa1",
            "e1": "OK",
            "n2": "etapa2_falla",
            "e2": "Alerta",
            "n3": "etapa3_efecto",
            "e3": "Fallo",
            "alerta": "síntoma corto",
            "A": "opción A",
            "B": "opción B",
            "C": "opción C",
            "correcta": "B",
            "p1": "paso 1",
            "p2": "paso 2",
            "p3": "paso 3",
            "p4": "paso 4",
        }
        self.assertFalse(etapa_3_4_pruebas._is_valid_visual_case_payload(placeholder_payload))

        valid_payload = {
            "titulo": "Falla de latencia en el servicio de autenticación de proyectos",
            "n1": "API Gateway",
            "e1": "Latencia 25 ms OK",
            "n2": "Servicio Auth",
            "e2": "Pool saturado 98%",
            "n3": "Tablero Proyectos",
            "e3": "Timeouts 504",
            "alerta": "El pool de conexiones de Auth alcanzó su límite bajo picos de concurrencia.",
            "A": "Fallo en el cliente web que no envía credenciales válidas al gateway.",
            "B": "Saturación en el pool de conexiones de Auth que genera timeouts 504 aguas abajo.",
            "C": "Problema visual en el tablero sin impacto en la latencia de red.",
            "correcta": "B",
            "p1": "Medir latencia por endpoint y uso del pool",
            "p2": "Inspeccionar logs de conexiones bloqueadas en Auth",
            "p3": "Aislar consultas lentas y ampliar pool controlado",
            "p4": "Validar recuperación sin errores 504 bajo carga",
        }
        self.assertTrue(etapa_3_4_pruebas._is_valid_visual_case_payload(valid_payload))

        with tempfile.TemporaryDirectory() as tmpdir:
            res_dir = Path(tmpdir)
            with patch.object(etapa_3_4_pruebas, "RESOURCES_DIR", res_dir):
                svg_path = etapa_3_4_pruebas.render_diagnostic_svg(
                    {
                        "titulo_diagrama": valid_payload["titulo"],
                        "nodos": [
                            {"nombre": valid_payload["n1"], "estado": valid_payload["e1"], "nivel": "ok"},
                            {"nombre": valid_payload["n2"], "estado": valid_payload["e2"], "nivel": "warn"},
                            {"nombre": valid_payload["n3"], "estado": valid_payload["e3"], "nivel": "err"},
                        ],
                        "alerta_sintoma": valid_payload["alerta"],
                    },
                    "vac_test_svg",
                )
                svg_text = svg_path.read_text(encoding="utf-8")
        self.assertIn("autenticación de proyectos", svg_text)
        self.assertIn("Servicio Auth", svg_text)

    def test_delete_application_and_no_categoria_origen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            apps_dir = data_dir / "postulaciones"
            index_path = data_dir / "index.json"
            with patch.object(etapa_1_ingesta, "DATA_DIR", data_dir), patch.object(
                etapa_1_ingesta, "APPLICATIONS_DIR", apps_dir
            ), patch.object(etapa_1_ingesta, "INDEX_PATH", index_path):
                entry = etapa_1_ingesta.save_application_record(
                    vacancy_id="vac_1",
                    markdown_text="# CV Test",
                    metadata={
                        "nombre": "Carlos Mejia",
                        "correo": "carlos@example.com",
                        "telefono": "3104567890",
                        "enlace_portafolio": "",
                    },
                    source_type="pdf",
                )
                self.assertNotIn("categoria_origen", entry)
                etapa_1_ingesta.save_json(index_path, [entry])
                post_id = entry["postulacion_id"]
                self.assertTrue((apps_dir / post_id).is_dir())

                deleted = etapa_1_ingesta.delete_application(post_id)
                self.assertTrue(deleted)
                self.assertFalse((apps_dir / post_id).exists())
                self.assertEqual(etapa_1_ingesta.load_json_list(index_path), [])


if __name__ == "__main__":
    unittest.main()
