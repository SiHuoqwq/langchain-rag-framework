"""Tests for explicit staging-and-backup Chroma reindex maintenance."""

import tempfile
import unittest
from pathlib import Path

from rag.maintenance.reindex import (
    ReindexSourceConflictError,
    activate_staging_index,
    discover_reindex_sources,
    require_existing_chroma_directory,
)


class ReindexSourceDiscoveryTests(unittest.TestCase):
    def test_existing_chroma_directory_requires_database_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            empty_directory = Path(temporary_directory) / "chroma"
            empty_directory.mkdir()

            with self.assertRaises(FileNotFoundError):
                require_existing_chroma_directory(empty_directory)

            self.assertEqual(list(empty_directory.iterdir()), [])

    def test_discovery_deduplicates_chunks_for_one_logical_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "guide.md"
            source.write_text("可重新处理的知识文档。", encoding="utf-8")
            metadatas = [
                {
                    "document_key": "uploads/guide.md",
                    "source": str(source),
                    "chunk_index": 0,
                },
                {
                    "document_key": "uploads/guide.md",
                    "source": str(source),
                    "chunk_index": 1,
                },
            ]

            sources = discover_reindex_sources(metadatas)

            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0].document_key, "uploads/guide.md")
            self.assertEqual(sources[0].path, source.resolve())

    def test_discovery_rejects_one_key_pointing_to_multiple_source_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first.md"
            second = root / "second.md"
            first.write_text("第一份内容。", encoding="utf-8")
            second.write_text("第二份内容。", encoding="utf-8")

            with self.assertRaises(ReindexSourceConflictError):
                discover_reindex_sources(
                    [
                        {
                            "document_key": "uploads/guide.md",
                            "source": str(first),
                        },
                        {
                            "document_key": "uploads/guide.md",
                            "source": str(second),
                        },
                    ]
                )

    def test_discovery_rejects_missing_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing.md"

            with self.assertRaises(FileNotFoundError):
                discover_reindex_sources(
                    [
                        {
                            "document_key": "uploads/missing.md",
                            "source": str(missing),
                        }
                    ]
                )


class IndexActivationTests(unittest.TestCase):
    @staticmethod
    def _make_index(path: Path, marker: str) -> None:
        path.mkdir(parents=True)
        (path / "marker.txt").write_text(marker, encoding="utf-8")

    def test_activation_keeps_old_index_as_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            production = root / "chroma"
            staging = root / "chroma-rebuild"
            backup = root / "backups" / "chroma-old"
            self._make_index(production, "old")
            self._make_index(staging, "new")

            result = activate_staging_index(
                production_directory=production,
                staging_directory=staging,
                backup_directory=backup,
                verify=lambda path: self.assertEqual(
                    (path / "marker.txt").read_text(encoding="utf-8"),
                    "new",
                ),
            )

            self.assertEqual(result, backup.resolve())
            self.assertEqual(
                (production / "marker.txt").read_text(encoding="utf-8"),
                "new",
            )
            self.assertEqual(
                (backup / "marker.txt").read_text(encoding="utf-8"),
                "old",
            )
            self.assertFalse(staging.exists())

    def test_activation_rolls_back_when_new_index_verification_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            production = root / "chroma"
            staging = root / "chroma-rebuild"
            backup = root / "backups" / "chroma-old"
            self._make_index(production, "old")
            self._make_index(staging, "new")

            with self.assertRaisesRegex(RuntimeError, "verification failed"):
                activate_staging_index(
                    production_directory=production,
                    staging_directory=staging,
                    backup_directory=backup,
                    verify=lambda path: (_ for _ in ()).throw(
                        RuntimeError("verification failed")
                    ),
                )

            self.assertEqual(
                (production / "marker.txt").read_text(encoding="utf-8"),
                "old",
            )
            failed_new = backup.with_name(f"{backup.name}-failed-new")
            self.assertEqual(
                (failed_new / "marker.txt").read_text(encoding="utf-8"),
                "new",
            )
            self.assertFalse(backup.exists())

    def test_activation_refuses_existing_failed_new_path_before_any_move(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            production = root / "chroma"
            staging = root / "chroma-rebuild"
            backup = root / "backups" / "chroma-old"
            failed_new = backup.with_name(f"{backup.name}-failed-new")
            self._make_index(production, "old")
            self._make_index(staging, "new")
            self._make_index(failed_new, "previous-failure")

            with self.assertRaises(FileExistsError):
                activate_staging_index(
                    production_directory=production,
                    staging_directory=staging,
                    backup_directory=backup,
                    verify=lambda path: None,
                )

            self.assertEqual(
                (production / "marker.txt").read_text(encoding="utf-8"),
                "old",
            )
            self.assertEqual(
                (staging / "marker.txt").read_text(encoding="utf-8"),
                "new",
            )
            self.assertFalse(backup.exists())


if __name__ == "__main__":
    unittest.main()
