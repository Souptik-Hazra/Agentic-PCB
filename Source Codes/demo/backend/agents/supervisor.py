class SupervisorAgent:
    """Coordinate specialist findings and validate generated inspection reports."""

    @staticmethod
    def _normalize_class(value):
        return "".join(char for char in str(value).casefold() if char.isalnum())

    @staticmethod
    def build_local_fallback_report(agent_findings, error=None):
        confirmed = []
        unverified = []
        detections_by_id = {}
        unidentified_detections = []
        for finding in (agent_findings or {}).values():
            finding = finding or {}
            for detection in finding.get("filtered_detections", []):
                detection_id = detection.get("detection_id")
                if not detection_id:
                    unidentified_detections.append(detection)
                    continue
                existing = detections_by_id.get(detection_id)
                if existing is None or (
                    str(existing.get("verification", "")).upper().startswith("LOCATED")
                    and not str(detection.get("verification", "")).upper().startswith("LOCATED")
                ):
                    detections_by_id[detection_id] = detection

        detections = [*detections_by_id.values(), *unidentified_detections]
        for detection in detections:
            verification = str(detection.get("verification", ""))
            item = f"{detection.get('class_name') or 'Unclassified anomaly'} ({detection.get('detection_id')}) - {verification}"
            (confirmed if "CONFIRMED" in verification.upper() else unverified).append(item)

        report = {
            "status": "Local evidence summary generated.",
            "executive_summary": (
                f"Inspection identified {len(detections)} candidate region(s). "
                f"{len(confirmed)} were marked confirmed by a specialist rule and "
                f"{len(unverified)} remain unverified."
            ),
            "verified_critical_defects": confirmed or ["None confirmed."],
            "unverified_or_low_risk": unverified or ["None."],
        }
        if error:
            report["provider_error"] = error
        return report

    @staticmethod
    def aggregate_specialists(state):
        agent_findings = {
            "trace_integrity": state.get("trace_findings"),
            "copper_geometry": state.get("copper_findings"),
            "hole_edge_integrity": state.get("hole_edge_findings"),
            "board_assessment": state.get("board_findings"),
        }
        detections_by_id = {
            item.get("detection_id"): dict(item)
            for item in state.get("detections", [])
            if item.get("detection_id")
        }
        board_findings = agent_findings.get("board_assessment") or {}
        for item in board_findings.get("filtered_detections", []):
            detection_id = item.get("detection_id")
            if detection_id:
                detections_by_id.setdefault(detection_id, dict(item))
        detections = list(detections_by_id.values())
        detections_by_id = {
            item["detection_id"]: item for item in detections
        }

        # Preserve region-level CGCV state separately from specialist status.
        for candidate in state.get("region_candidates", []):
            region_id = candidate.get("region_id")
            if region_id in detections_by_id:
                detections_by_id[region_id]["cgcv_verification_state"] = candidate.get(
                    "verification_state"
                )

        verifications_by_id = {}
        for agent_name, findings in agent_findings.items():
            findings = findings or {}
            for detection in findings.get("filtered_detections", []):
                detection_id = detection.get("detection_id")
                verification = detection.get("verification")
                if detection_id and verification and detection_id not in verifications_by_id:
                    verifications_by_id[detection_id] = verification

            # Specialist ROI evidence is a list of region-level records.
            # BoardAssessmentAgent instead supplies a board-summary dictionary;
            # it remains available in agent_findings but is not region evidence.
            # Merge both primary and contextual specialist evidence so the
            # UI/report can show which agents actually reviewed each region.
            for evidence_key in ("opencv_evidence", "contextual_evidence"):
                evidence_items = findings.get(evidence_key, [])
                if not isinstance(evidence_items, (list, tuple)):
                    continue
                for evidence in evidence_items:
                    if not isinstance(evidence, dict):
                        continue
                    region_id = evidence.get("region_id") or evidence.get("detection_id")
                    detection = detections_by_id.get(region_id)
                    if detection is None:
                        continue
                    cgcv_state = evidence.get("cgcv_verification_state")
                    if cgcv_state:
                        detection.setdefault("cgcv_verification_state", cgcv_state)
                    specialist_status = evidence.get("specialist_analysis_status")
                    if specialist_status:
                        detection.setdefault("specialist_analysis_statuses", {})[
                            agent_name
                        ] = specialist_status

        for detection in detections:
            verification = verifications_by_id.get(detection.get("detection_id"))
            if verification:
                detection["verification"] = verification
        return {"agent_findings": agent_findings, "detections": detections}

    def validate_report(self, state):
        final_report = state.get("final_report") or {}
        if final_report.get("report_source") not in ("gemini", "groq"):
            return {"validation_feedback": None}

        report = final_report.get("report") or {}
        required_fields = {
            "executive_summary": str,
            "visual_validation": list,
            "root_causes": list,
            "actionable_recommendations": list,
        }
        errors = [
            f"{field} must be a {expected_type.__name__}."
            for field, expected_type in required_fields.items()
            if not isinstance(report.get(field), expected_type)
        ]
        # Build the validation index from every available candidate source.
        # This keeps anomaly-only regions valid even if a specialist did not
        # copy them into the legacy detector list.
        detection_sources = [
            *(state.get("detections") or []),
            *(state.get("region_candidates") or []),
        ]
        for finding in (state.get("agent_findings") or {}).values():
            detection_sources.extend((finding or {}).get("filtered_detections", []))

        detections = {}
        for detection in detection_sources:
            detection_id = detection.get("detection_id") or detection.get("region_id")
            if detection_id:
                canonical_id = str(detection_id).strip()
                detections.setdefault(canonical_id.casefold(), {
                    **detection,
                    "detection_id": canonical_id,
                })

        attached_ids = {
            str(value).strip().casefold()
            for value in (state.get("report_attached_crop_ids") or [])
            if value is not None and str(value).strip()
        }
        expected_ids = set(detections)
        expected_ids.update(attached_ids)
        reported_ids = set()
        visual_validation = report.get("visual_validation")
        if not isinstance(visual_validation, list):
            visual_validation = []
        for item in visual_validation:
            if not isinstance(item, dict) or any(
                not isinstance(item.get(key), str) or not item[key].strip()
                for key in ("id", "class", "status", "observation")
            ):
                errors.append("Each visual_validation row needs non-empty id, class, status, and observation.")
                continue
            detection_id = item["id"].strip()
            detection = detections.get(detection_id.casefold())
            if detection is None:
                errors.append(f"Unknown detection id '{detection_id}'.")
                continue
            canonical_id = detection["detection_id"]
            expected_class = detection.get("class_name") or "Unclassified anomaly"
            item["id"] = canonical_id
            if self._normalize_class(item["class"]) != self._normalize_class(expected_class):
                errors.append(f"Class mismatch for {canonical_id}.")
            else:
                item["class"] = expected_class
            status = item["status"].strip().casefold()
            has_crop = canonical_id.casefold() in attached_ids
            if "not visually inspected" in status or "no crop attached" in status:
                normalized_status = "NOT_VISUALLY_INSPECTED"
            elif "inconclusive" in status or "ambiguous" in status or "possible false positive" in status:
                normalized_status = "INCONCLUSIVE"
            elif "contradict" in status or "not supported" in status or "inconsistent" in status:
                normalized_status = "VISUAL_CONTRADICTS_PREDICTION"
            elif "support" in status or "consistent" in status:
                normalized_status = "VISUAL_SUPPORTS_PREDICTION"
            elif status in {
                "visual_supports_prediction", "visual_contradicts_prediction",
                "inconclusive", "not_visually_inspected",
            }:
                normalized_status = status.upper()
            else:
                normalized_status = None

            if normalized_status is None:
                errors.append(f"Unsupported visual status for {canonical_id}.")
            elif has_crop and normalized_status == "NOT_VISUALLY_INSPECTED":
                errors.append(f"Crop exists but {canonical_id} was marked not visually inspected.")
            elif not has_crop and normalized_status != "NOT_VISUALLY_INSPECTED":
                errors.append(f"{canonical_id} cannot receive a visual assessment without a crop.")
            else:
                item["status"] = normalized_status

            observation = item["observation"].casefold()
            if any(term in observation for term in ("false positive", "confirmed defect", "defect is absent")):
                errors.append(f"Unsupported final conclusion in visual observation for {canonical_id}.")
            reported_ids.add(canonical_id.casefold())

        for detection_id in sorted(expected_ids - reported_ids):
            detection = detections.get(detection_id.casefold())
            if detection is None:
                errors.append(f"Missing detection data for visual_validation ID '{detection_id}'.")
                continue
            canonical_id = detection["detection_id"]
            verification = detection.get("verification") or "not provided"
            has_crop = canonical_id.casefold() in attached_ids
            visual_validation.append({
                "id": canonical_id,
                "class": detection.get("class_name") or "Unclassified anomaly",
                "status": "Inconclusive" if has_crop else "Not visually inspected (no crop attached)",
                "observation": (
                    "Provider omitted an assessment for the attached crop; "
                    if has_crop else "Specialist verification: "
                ) + f"{verification}.",
            })
        report["visual_validation"] = visual_validation
        if errors and state.get("retry_count", 0) < 1:
            feedback = " ".join(errors)
            print(f"[validation] retrying report: {feedback}")
            return {"validation_feedback": feedback, "retry_count": state.get("retry_count", 0) + 1}
        if not errors:
            return {"validation_feedback": None}
        feedback = " ".join(errors)
        print(f"[validation] retry exhausted: {feedback}")
        return {
            "validation_feedback": None,
            "final_report": {
                "report_source": "fallback",
                "report": self.build_local_fallback_report(
                    state.get("agent_findings", {}),
                    "AI report failed validation after retry. " + feedback,
                ),
            },
        }
