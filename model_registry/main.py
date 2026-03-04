import shutil
import warnings
import joblib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Literal, TypeAlias, Optional, Final
from contextlib import contextmanager
import pandas as pd

from .utils import (_sha256_file,
                    _as_path_if_exists,
                    _get_last_version_of_experiment,
                    YamlAccess)

ProjectSchemaType: TypeAlias = dict[str, 
                                    Literal["model", "score", "dataset", "model_params", "other", "artifact"]
                                    ]

METADATA_PATH: Final = Path("YOUR_METADATA_PATH")
PROJECT_INDEX_FILE: Final = METADATA_PATH / "PROJECT_DIRS.yml"

@dataclass
class ProjectManager:
    _registry: "ModelRegistry"
    root_dir: Path
    _tracking: YamlAccess = field(init=False)
    def __post_init__(self):
        METADATA_PATH.mkdir(parents=True, exist_ok=True)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._tracking = YamlAccess(PROJECT_INDEX_FILE)

        if not PROJECT_INDEX_FILE.exists():
            self._tracking.save_all({})

    def create(self,
               project_name: str,
               project_schema: ProjectSchemaType
               ) -> Path:
        project_dir = self.root_dir / project_name
        project_dir.mkdir(parents=True, exist_ok=True)
        allowed = {"model", "score", "dataset", "model_params", "other", "artifact"}

        for k, v in project_schema.items():
            if v not in allowed:
                raise ValueError(f"{v} is invalid schema type")

        YamlAccess(project_dir / "project_schema.yml").save_all(project_schema)

        self._tracking.save_part({
            project_name: str(project_dir.resolve())
        })

        return project_dir

    def delete(self, 
               project_name: str
               ) -> None:
        data = self._tracking.get()
        project_path = data.get(project_name)
        if not project_path:
            raise KeyError(f"project {project_name} not found")

        project_path = Path(project_path)
        if project_path.exists():
            shutil.rmtree(project_path)

        data.pop(project_name, None)
        self._tracking.save_all(data)

    def get_all(self) -> dict[str, str]:
        return self._tracking.get()

@dataclass
class ExperimentManager:
    _registry: "ModelRegistry"
    root_dir: Path
    _have_active_session: bool = False
    _log_params: dict[str, Any] = field(default_factory=dict)

    def log_param(self, name: str, value: Any) -> None:
        if not self._have_active_session:
            warnings.warn("log_param called outside experiment")
            return
        self._log_params[name] = value

    def _save_logged_params(self, experiment_path: Path):
        schema: ProjectSchemaType = self._project_schema
        params = {"score": {},
                  "model_params": {},
                  "other": {},
                  }

        artifacts_dir = experiment_path / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        artifacts_index = {}
        for key, value in self._log_params.items():
            kind = schema.get(key)
            if kind is None: raise KeyError(f"{key} not defined in project schema")
            if kind in {"model", "dataset", "artifact"}:
                src_path = _as_path_if_exists(value)
                if src_path:
                    dst = (artifacts_dir / f"{key}{src_path.suffix}"
                           if src_path.is_file()
                           else artifacts_dir / key)
                    
                    if src_path.is_dir():
                        shutil.copytree(src_path, dst)
                        artifacts_index[key] = {"kind": kind,
                                                "type": "directory",
                                                "path": str(dst.relative_to(experiment_path)),
                                                }
                    else:
                        shutil.copy2(src_path, dst)
                        artifacts_index[key] = {"kind": kind,
                                                "type": "file",
                                                "path": str(dst.relative_to(experiment_path)),
                                                "size_bytes": dst.stat().st_size,
                                                "sha256": _sha256_file(dst),
                                                }
                else:
                    dst = artifacts_dir / f"{key}.pkl"
                    joblib.dump(value, dst)
                    artifacts_index[key] = {"kind": kind,
                                            "type": "joblib",
                                            "path": str(dst.relative_to(experiment_path)),
                                            "size_bytes": dst.stat().st_size,
                                            "sha256": _sha256_file(dst),
                                            }

            else:
                params[kind][key] = value

        for kind, payload in params.items():
            if payload:
                YamlAccess(experiment_path / f"{kind}.yml").save_all(payload)

        meta = {"project": self._project_name,
                "experiment": self._experiment_name,
                "version": self._version_name,
                "artifacts": artifacts_index}

        YamlAccess(experiment_path / "meta.yml").save_all(meta)

        if self._verbose:
            print(f"Experiment saved in {experiment_path}")

    def _resolve_project_dir(self, project_name: Optional[str]):
        projects = self._registry.project.get_all()
        if project_name:
            path = projects.get(project_name)
            if not path:
                raise KeyError(f"{project_name} not found")
            return project_name, Path(path)

        if len(projects) == 1:
            name = next(iter(projects))
            warnings.warn(f"Using only project: {name}")
            return name, Path(projects[name])

        raise KeyError("project_name required")

    @contextmanager
    def start_experiment(self,
                         experiment_name: str,
                         project_name: str | None = None,
                         version: int | None = None,
                         verbose: bool = True,
                         ) -> Generator[None, None, None]:
        proj_name, project_dir = self._resolve_project_dir(project_name)
        schema_path = project_dir / "project_schema.yml"
        if not schema_path.exists():
            raise FileNotFoundError("project_schema.yml missing")

        self._project_schema = YamlAccess(schema_path).get()
        exp_root = project_dir / experiment_name

        if version is not None:
            version_name = f"version_{version}"
        else:
            last = _get_last_version_of_experiment(exp_root)
            version_name = f"version_{last + 1}"

        experiment_path = exp_root / version_name
        experiment_path.mkdir(parents=True, exist_ok=True)

        self._verbose = verbose
        self._have_active_session = True
        self._project_name = proj_name
        self._experiment_name = experiment_name
        self._version_name = version_name

        try:
            yield
        finally:
            self._have_active_session = False
            try:
                self._save_logged_params(experiment_path)
            finally:
                self._log_params = {}
                for attr in ("_project_schema",
                             "_verbose",
                             "_project_name",
                             "_experiment_name",
                             "_version_name"
                             ):
                    if hasattr(self, attr):
                        delattr(self, attr)

    def delete(self,
               experiment_name: str,
               project_name: str,
               version: int | None = None
               ):

        projects = self._registry.project.get_all()
        project_path = projects.get(project_name)
        if not project_path:
            raise KeyError("project not found")

        project_path = Path(project_path)
        experiment_path = project_path / experiment_name
        if not experiment_path.exists():
            raise KeyError("experiment not found")

        if version is not None:
            version_path = experiment_path / f"version_{version}"
            if not version_path.exists():
                raise KeyError("version not found")

            shutil.rmtree(version_path)
            if not any(experiment_path.iterdir()):
                experiment_path.rmdir()
        else:
            shutil.rmtree(experiment_path)

    def get_excel(self, 
                  project_name: str, 
                  output_path: str | Path, 
                  experiment_name: Optional[str] = None
                  ) -> Path:
        projects = self._registry.project.get_all()
        if project_name not in projects:
            raise KeyError(f"Project '{project_name}' not found")
        
        project_dir = Path(projects[project_name])
        output_path = Path(output_path)
        rows = []
        
        for exp_dir in project_dir.iterdir():
            if not exp_dir.is_dir():
                continue

            if exp_dir.name.endswith('.yml'): 
                continue

            if experiment_name and exp_dir.name != experiment_name:
                continue

            for version_dir in exp_dir.iterdir():
                if not version_dir.is_dir() or not version_dir.name.startswith("version_"):
                    continue
                
                row_data = {
                    "project": project_name,
                    "experiment": exp_dir.name,
                    "version": version_dir.name
                }
                
                files_map = [
                    ("score.yml", "score"),
                    ("model_params.yml", "param"),
                    ("other.yml", "other")
                ]
                
                for file_name, prefix in files_map:
                    file_path = version_dir / file_name
                    if file_path.exists():
                        try:
                            content = YamlAccess(file_path).get()
                            if isinstance(content, dict):
                                for k, v in content.items():
                                    if isinstance(v, (list, dict)):
                                        v = str(v)
                                    row_data[f"{prefix}_{k}"] = v
                        except Exception:
                            continue
                meta_path = version_dir / "meta.yml"
                if meta_path.exists():
                    try:
                        meta = YamlAccess(meta_path).get()
                        if isinstance(meta, dict):
                            if "artifacts" in meta:
                                row_data["artifacts_count"] = len(meta["artifacts"])
                    except Exception:
                        pass
                
                rows.append(row_data)
        
        if not rows:
            warnings.warn(f"No experiments found for project '{project_name}' to export.")
            df = pd.DataFrame()
        else:
            df = pd.DataFrame(rows)
            df = df.sort_values(by=["experiment", "version"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_excel(output_path, index=False)
        
        return output_path

class ModelRegistry:
    def __init__(self, root_dir: str | Path | None = None):
        if root_dir is None:
            root_dir = Path.cwd() / "ModelRegistry"
        self.root_dir = Path(root_dir)
        self.project = ProjectManager(self, self.root_dir)
        self.experiment = ExperimentManager(self, self.root_dir)

MiniFlow = ModelRegistry()