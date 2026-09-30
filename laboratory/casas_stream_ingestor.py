import os
import zipfile
import re
from datetime import datetime
from typing import Iterator, Tuple, List, Dict, Any, Optional
from openeda.models import Event

class CASASStreamIngestor:
    """
    Ingestor para datasets no formato CASAS (ex: dataset de Parkinson).
    Capaz de ler tanto um arquivo único (.zip ou .txt) quanto um diretório
    contendo múltiplos arquivos de pacientes (.zip ou .txt).
    """

    def __init__(self, data_path: str):
        self.data_path = os.path.abspath(data_path)
        self.ground_truth: List[Dict[str, Any]] = []
        self.patient_files: List[str] = []
        self.current_patient_id: str = ""

        # Lógica de varredura: suporta diretório ou arquivo único
        if os.path.isdir(self.data_path):
            candidates = [
                os.path.join(self.data_path, f)
                for f in os.listdir(self.data_path)
                if (f.endswith('.zip') or f.endswith('.txt')) and not f.startswith('.')
            ]
            # Ordenação natural determinística
            candidates.sort(key=lambda x: [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', os.path.basename(x))])
            self.patient_files = candidates
            if self.patient_files:
                self.current_patient_id = self._extract_patient_id_from_path(self.patient_files[0])
        else:
            self.patient_files = [self.data_path]
            self.current_patient_id = self._extract_patient_id_from_path(self.data_path)

    def _extract_patient_id_from_path(self, path: str) -> str:
        """Extrai o identificador do paciente a partir do nome do arquivo (ex: '8.zip' -> '8', 'SA52.zip' -> 'SA52')."""
        base = os.path.basename(path)
        # Remove extensões e sufixos como _master_file
        name = os.path.splitext(base)[0]
        name = re.sub(r'_master(_file)?|_other|_spss', '', name, flags=re.IGNORECASE)
        return name

    def _parse_line(self, line: str) -> Tuple[Optional[Event], bool]:
        """
        Interpreta uma linha do arquivo mestre CASAS e retorna um Event e 
        uma flag booleana indicando se é ground truth de anomalia/erro.
        Formato esperado: Data \t Hora \t [Contextos] \t Payload
        """
        parts = line.strip().split('\t')
        if len(parts) < 3:
            return None, False

        date_str = parts[0].strip()
        time_str = parts[1].strip()

        # Bloco de contextos como "[6 Activities:2][Medication:2]" ou "[New Participant:8]"
        context_str = parts[2].strip()

        # Payload pode ser vazio ou conter texto
        payload_str = parts[3].strip() if len(parts) > 3 else ""

        # Timestamp
        try:
            timestamp = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            try:
                timestamp = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
            except ValueError:
                timestamp = datetime.now()

        # Extrai contextos entre colchetes
        contexts = re.findall(r'\[(.*?)\]', context_str)
        task_name = "Unknown"

        # Atualiza patient_id se presente na linha (ex: [New Participant:8])
        for c in contexts:
            if "participant" in c.lower():
                c_parts = c.split(':')
                if len(c_parts) > 1 and c_parts[1].strip():
                    self.current_patient_id = c_parts[1].strip()

        if contexts:
            # Tipicamente o segundo contexto é a tarefa principal (ex: "Medication:2")
            if len(contexts) > 1 and not contexts[0].lower().startswith("new participant"):
                task_name = contexts[1].split(':')[0].strip()
            else:
                task_name = contexts[0].split(':')[0].strip()

        # Detecção de Ground Truth para intervenção proativa (anomalias, substituições incorretas, erros)
        is_ground_truth = False
        gt_keywords = ['error', 'interruption', 'out of order', 'early', 'late', 'ie', 'microslip', 'wrong']
        combined_text = (context_str + " " + payload_str).lower()
        if any(kw in combined_text for kw in gt_keywords):
            is_ground_truth = True

        event = Event(
            task_name=task_name,
            source={"dataset": "CASAS", "file": os.path.basename(self.data_path)},
            timestamp=timestamp,
            payload={
                "contexts": contexts,
                "raw_payload": payload_str,
                "original_line": line.strip(),
                "patient_id": self.current_patient_id
            }
        )

        return event, is_ground_truth

    def read_stream(self) -> Iterator[Event]:
        """
        Varre iterativamente todos os arquivos de pacientes identificados 
        e gera um fluxo contínuo unificado de eventos.
        """
        self.ground_truth = []

        for file_path in self.patient_files:
            self.current_patient_id = self._extract_patient_id_from_path(file_path)
            print(f"[Ingestor] Carregando dados do paciente: {self.current_patient_id} (Arquivo: {os.path.basename(file_path)})")

            if file_path.endswith('.zip'):
                with zipfile.ZipFile(file_path, 'r') as z:
                    txt_files = [f for f in z.namelist() if f.endswith('.txt') and 'master' in f.lower()]
                    if not txt_files:
                        txt_files = [f for f in z.namelist() if f.endswith('.txt') and not f.endswith('_other.txt')]
                    if not txt_files:
                        txt_files = [f for f in z.namelist() if f.endswith('.txt')]

                    if txt_files:
                        target_file = txt_files[0]
                        with z.open(target_file) as f:
                            for line_bytes in f:
                                line_str = line_bytes.decode('utf-8', errors='ignore')
                                event, is_gt = self.parse_and_track(line_str)
                                if event:
                                    yield event
            else:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        event, is_gt = self.parse_and_track(line)
                        if event:
                            yield event

    def parse_and_track(self, line: str) -> Tuple[Optional[Event], bool]:
        event, is_gt = self._parse_line(line)
        if event and is_gt:
            self.ground_truth.append({
                "event_id": event.event_id,
                "patient_id": event.payload.get("patient_id", self.current_patient_id),
                "timestamp": event.timestamp,
                "task_name": event.task_name,
                "details": event.payload.get("raw_payload", "")
            })
        return event, is_gt

    def get_ground_truth(self) -> List[Dict[str, Any]]:
        return self.ground_truth
