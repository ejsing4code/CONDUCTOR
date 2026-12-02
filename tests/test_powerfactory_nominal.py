"""Exercise solver selection through upload, nominal assessment, and restore."""

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pandas.testing import assert_frame_equal
import pandapower as pp
import pandapower.networks as pn

import main_backend as mb
import powerfactory_load_flow as pf


class PowerFactoryNominalTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(self.enterContext(tempfile.TemporaryDirectory()))
        systems, data = scratch / "systems", scratch / "data"
        self.enterContext(patch.dict(os.environ, {"GRID_PROFILE": "pglib_case14"}))
        self.enterContext(patch.multiple(
            mb,
            SYSTEMS_DIR=str(systems), DATA_FILES_DIR=str(data),
            _LAST_UPLOAD_SENTINEL=str(systems / "last_uploaded.json"),
            _LAST_TIMESERIES_SENTINEL=str(data / "last_uploaded_timeseries.json"),
            _LAST_FORECAST_SENTINEL=str(data / "last_uploaded_forecast.json"),
            _PROPOSALS_FILE=str(systems / "proposals.json"),
            _ASSUMPTIONS_FILE=str(systems / "assumptions.json"),
            _SCENARIO_FILE=str(scratch / "scenario.json"),
            app_data=mb.app_data.copy(), substations=list(mb.substations),
            PG_MAX_DATA=mb.PG_MAX_DATA.copy(),
        ))

    @staticmethod
    def upload(client, net, **form):
        return client.post("/api/network/upload", data=form, files={
            "file": ("grid.json", io.BytesIO(pp.to_json(net).encode()), "application/json"),
        })

    def test_incomplete_slack_metadata_is_rejected_without_replacing_network(self):
        net = pn.case9()
        net["powerfactory_operating_point"] = {"pandapower_options": {"run_control": False}}
        with TestClient(mb.app) as client:
            response = self.upload(client, net)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["load_flow_solver"], pf.STANDARD_SOLVER)
            sweep = client.post("/api/contingency/simulate_all", json={"data_source": "nominal"})
            self.assertEqual(sweep.status_code, 200, sweep.text)
            self.assertEqual(sweep.json()["total_outages_tested"], len(net.line) + len(net.trafo))
            previous = mb.app_data["net"]
            stored = Path(mb._LAST_UPLOAD_SENTINEL).read_bytes()
            net["powerfactory_slack_limits"] = {}
            response = self.upload(client, net)
            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn("enforce_q_lims", response.json()["detail"])
            self.assertIs(mb.app_data["net"], previous)
            self.assertEqual(Path(mb._LAST_UPLOAD_SENTINEL).read_bytes(), stored)

    def test_nominal_solver_matches_export_before_and_after_restore(self):
        net = pn.case14()
        source = net.ext_grid.iloc[0]
        net["powerfactory_slack_limits"] = {
            "source": "External grid", "ext_grid_index": int(source.name),
            "bus_index": int(source.bus), "vm_set_pu": float(source.vm_pu),
            "min_q_mvar": -1000.0, "max_q_mvar": 1000.0,
        }
        net["powerfactory_operating_point"] = {"pandapower_options": {
            "run_control": False, "enforce_q_lims": True, "enforce_p_lims": False, "numba": False,
        }}
        self.assert_export_matches(net)

    def assert_export_matches(self, net):
        scripts = Path(__file__).resolve().parents[2] / "powerfactory-to-pandapower" / "scripts"
        if not (scripts / "load_flow_solver.py").is_file():
            self.skipTest("The workspace's shared PowerFactory solver is required for this integration test.")
        solve = pf.solve_limit_aware
        expected = solve(net)
        results = []

        def capture(model):
            solved = solve(model)
            results.append(solved)
            return solved

        with patch.object(pf, "solve_limit_aware", capture):
            with TestClient(mb.app) as client:
                response = self.upload(client, net, tap_policy="neutral")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["load_flow_solver"], pf.LIMIT_AWARE_SOLVER)
                self.assertEqual(response.json()["n_gens_remaining"], len(net.gen))
                self.assertEqual(response.json()["tap_policy_applied"], "current")
                self.assert_nominal_solver(client)
                snapshot = client.post("/api/network/snapshot", json={"data_source": "nominal"})
                self.assertEqual(snapshot.status_code, 200, snapshot.text)
                report = snapshot.json()
                self.assertEqual(report["load_flow_solver"], pf.LIMIT_AWARE_SOLVER)
                self.assertTrue(report["power_flow_converged"])
                self.assertAlmostEqual(report["ext_grid"]["P_import_mw"], expected.res_ext_grid.p_mw.sum(), places=4)
                self.assertAlmostEqual(report["ext_grid"]["Q_mvar"], expected.res_ext_grid.q_mvar.sum(), places=4)
            with TestClient(mb.app) as client:
                self.assertEqual(mb.app_data["grid_profile"]["load_flow_solver"], pf.LIMIT_AWARE_SOLVER)
                self.assert_nominal_solver(client)

        self.assertEqual(len(results), 5)
        for result in results:
            for table in ("res_bus", "res_line", "res_trafo", "res_load", "res_gen", "res_sgen", "res_ext_grid", "trafo"):
                assert_frame_equal(result[table], expected[table], check_exact=True)
            self.assertEqual(result.powerfactory_slack_result, expected.powerfactory_slack_result)

    def assert_nominal_solver(self, client):
        response = client.post("/api/grid/rsa", json={"data_source": "nominal"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["load_flow_solver"], pf.LIMIT_AWARE_SOLVER)

    def test_nominal_line_and_generator_outages(self):
        scripts = Path(__file__).resolve().parents[2] / "powerfactory-to-pandapower" / "scripts"
        if not (scripts / "load_flow_solver.py").is_file():
            self.skipTest("The workspace's shared PowerFactory solver is required for this integration test.")
        net = pp.create_empty_network(sn_mva=100)
        slack = pp.create_bus(net, 110, name="Grid bus")
        generation = pp.create_bus(net, 110, name="Generation bus")
        radial = pp.create_bus(net, 110, name="Radial load bus")
        low_side = pp.create_bus(net, 20, name="Low-side bus")
        pp.create_ext_grid(net, slack, name="External grid")
        pp.create_line_from_parameters(net, slack, generation, 10, 0.1, 0.4, 0, 1, name="Main line")
        radial_line = int(pp.create_line_from_parameters(net, slack, radial, 10, 0.1, 0.4, 0, 1, name="Radial line"))
        pp.create_transformer_from_parameters(
            net, generation, low_side, sn_mva=20, vn_hv_kv=110, vn_lv_kv=20,
            vk_percent=10, vkr_percent=0.5, pfe_kw=0, i0_percent=0,
        )
        gen = int(pp.create_gen(net, generation, p_mw=10, vm_pu=1.01, min_q_mvar=-100, max_q_mvar=100, name="Plant"))
        pp.create_sgen(net, slack, p_mw=1, name="Wind")
        pp.create_sgen(net, slack, p_mw=1, name="Negative load")
        pp.create_load(net, generation, p_mw=20, q_mvar=11, const_z_q_percent=100)
        pp.create_load(net, radial, p_mw=4, q_mvar=0)
        net["powerfactory_slack_limits"] = {
            "source": "External grid", "ext_grid_index": 0, "bus_index": slack,
            "vm_set_pu": 1.0, "min_q_mvar": -100.0, "max_q_mvar": 10.0,
        }
        net["powerfactory_operating_point"] = {
            "pandapower_options": {"run_control": False, "enforce_q_lims": True, "enforce_p_lims": False, "numba": False},
            "generators": [
                {"source": "Grid\\Plant.ElmSym", "active": True, "parallel_units": 1},
                {"source": "Grid\\Wind.ElmGenstat", "active": True, "parallel_units": 1},
            ],
        }

        def find(results, kind, idx):
            return next(row for row in results if (row["element_type"], row["element_index"]) == (kind, idx))

        with TestClient(mb.app) as client:
            uploaded = self.upload(client, net)
            self.assertEqual(uploaded.status_code, 200, uploaded.text)

            def post(path, **params):
                response = client.post(f"/api/contingency/{path}", json={"data_source": "nominal", **params})
                self.assertEqual(response.status_code, 200, response.text)
                return response.json()

            generator = post("simulate", element_type="gen", element_index=gen)
            line = post("simulate", element_type="line", element_index=radial_line)
            sweep = post("simulate_all")
            self.assertEqual(sweep["load_flow_solver"], pf.LIMIT_AWARE_SOLVER)
            self.assertEqual(sweep["total_outages_tested"], 4)
            self.assertTrue(sweep["coverage_complete"])
            self.assertTrue(generator["converged"], generator)
            self.assertEqual(generator["powerfactory_slack_result"]["binding_limit"], "upper")
            self.assertAlmostEqual(generator["powerfactory_slack_result"]["q_mvar"], 10.0, places=4)
            self.assertEqual(line["unsupplied_load_mw"], 4.0)
            for single, kind, idx in ((generator, "gen", gen), (line, "line", radial_line)):
                row = find(sweep["outage_results"], kind, idx)
                for key in ("converged", "total_violations", "unsupplied_load_mw", "powerfactory_slack_result"):
                    self.assertEqual(single[key], row[key])
            self.assertFalse(sweep["system_n1_secure"])
            self.assertEqual(
                client.post("/api/contingency/simulate", json={
                    "data_source": "nominal", "element_type": "trafo", "element_index": 0,
                }).status_code, 400,
            )

            candidates = mb._powerfactory_outage_candidates

            def reverse_candidates(model):
                entries, pending = candidates(model)
                return dict(reversed(list(entries.items()))), pending

            with patch.object(mb, "_powerfactory_outage_candidates", reverse_candidates):
                reversed_sweep = post("simulate_all")
            self.assertEqual(sweep["outage_results"], list(reversed(reversed_sweep["outage_results"])))
            self.assertTrue(mb.app_data["net"].line.in_service.all())
            self.assertTrue(mb.app_data["net"].gen.in_service.all())

            solve = pf.solve_limit_aware

            def fail_on_island(model):
                if not model.line.at[radial_line, "in_service"]:
                    raise RuntimeError("synthetic solver failure")
                return solve(model)

            with patch.object(pf, "solve_limit_aware", fail_on_island):
                failed = post("simulate", element_type="line", element_index=radial_line)
                failed_sweep = post("simulate_all")
            self.assertFalse(failed["converged"])
            self.assertEqual(failed["unsupplied_load_mw"], 4.0)
            failed_row = find(failed_sweep["outage_results"], "line", radial_line)
            self.assertFalse(failed_row["converged"])
            self.assertEqual(failed_row["unsupplied_load_mw"], 4.0)
            self.assertIn(failed_row["name"], failed_sweep["non_converged_outages"])

            mb.app_data["net"].powerfactory_operating_point["generators"][0]["parallel_units"] = 2
            incomplete = post("simulate_all")
            self.assertFalse(incomplete["coverage_complete"])
            self.assertFalse(incomplete["system_n1_secure"])
            self.assertEqual(incomplete["untested_generator_outages"][0]["name"], "Plant")
