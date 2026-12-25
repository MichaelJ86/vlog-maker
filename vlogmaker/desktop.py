"""VLog Maker – Windows desktop window (PySide6 / Qt).

* drag & drop video files or whole folders onto the window
* Ctrl+V pastes videos copied in Explorer (or a folder path copied as text)
* thumbnails, per-clip captions, style / music / options, progress bar
"""
import datetime as dt
import json
import os
import re
import sys
import time
import traceback

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThread, QThreadPool, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog,
                               QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSplitter, QVBoxLayout,
                               QWidget, QDialog, QDialogButtonBox)

from . import editor, ffm, music, orient, styles
from .paths import BASE, BGM_DIR, OUT_DIR, WORK_DIR

THUMB_DIR = os.path.join(WORK_DIR, "썸네일")
for d in (OUT_DIR, WORK_DIR, THUMB_DIR, BGM_DIR):
    os.makedirs(d, exist_ok=True)

ACCENT = "#d9825b"
QSS = f"""
QMainWindow, QWidget {{ background: #faf6f0; color: #3b302a;
  font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', 'Gowun Dodum', sans-serif; font-size: 10pt; }}
QGroupBox {{ background: #ffffff; border: 1px solid #ece3d8; border-radius: 12px;
  margin-top: 14px; padding: 14px 12px 10px 12px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 14px; padding: 0 6px; color: {ACCENT}; }}
QLineEdit, QComboBox {{ background: #fff; border: 1px solid #e3d8cc; border-radius: 8px; padding: 6px 8px; }}
QComboBox QAbstractItemView {{ background: #fff; selection-background-color: #fbe3d3; }}
QPushButton {{ background: #efe6dc; border: 0; border-radius: 8px; padding: 7px 12px; }}
QPushButton:hover {{ background: #e8dccf; }}
QPushButton#go {{ background: {ACCENT}; color: white; font-size: 14pt; font-weight: bold;
  padding: 14px; border-radius: 12px; }}
QPushButton#go:disabled {{ background: #e5c2b0; }}
QListWidget {{ background: #fffaf5; border: 2px dashed #e2cdb9; border-radius: 14px; padding: 8px; }}
QListWidget::item {{ border-radius: 8px; padding: 4px; }}
QListWidget::item:selected {{ background: #fbe3d3; color: #3b302a; }}
QProgressBar {{ background: #f0e6dc; border: 0; border-radius: 6px; height: 12px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 6px; }}
QGroupBox QLabel, QGroupBox QCheckBox, QGroupBox QWidget#row {{ background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #c9b8a8; border-radius: 4px; background: #fff; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox::indicator:disabled {{ background: #f0ebe5; }}
QLabel#hint {{ color: #8a7b70; font-size: 9pt; }}
QPushButton#fxchoice {{ background: #fff; border: 1px solid #e3d8cc; border-radius: 8px; padding: 5px 4px; font-size: 9pt; }}
QPushButton#fxchoice:hover {{ border-color: {ACCENT}; }}
QPushButton#fxchoice:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: bold; }}
QPushButton#fxchoice:disabled {{ color: #c9bdb2; }}
QPushButton#choice {{ background: #fff; border: 2px solid #e3d8cc; border-radius: 10px; padding: 10px 18px;
  font-size: 11pt; font-weight: bold; color: #6b5a4e; }}
QPushButton#choice:hover {{ border-color: {ACCENT}; }}
QPushButton#choice:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; }}
QLabel#title {{ font-size: 18pt; font-weight: bold; }}
"""


class ChoiceButtons(QWidget):
    """A row of buttons where one is picked (one click), with QComboBox-like methods."""
    currentTextChanged = Signal(str)

    def __init__(self, items, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QButtonGroup
        self.setObjectName("row")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.items = list(items)
        for i, name in enumerate(self.items):
            b = QPushButton(name)
            b.setObjectName("choice")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.group.addButton(b, i)
            lay.addWidget(b)
        lay.addStretch(1)
        if self.items:
            self.group.button(0).setChecked(True)
        self.group.idClicked.connect(lambda i: self.currentTextChanged.emit(self.items[i]))

    def currentText(self):
        i = self.group.checkedId()
        return self.items[i] if 0 <= i < len(self.items) else ""

    def findText(self, text):
        return self.items.index(text) if text in self.items else -1

    def setCurrentIndex(self, i):
        if 0 <= i < len(self.items):
            self.group.button(i).setChecked(True)
            self.currentTextChanged.emit(self.items[i])


def icon_path():
    for p in (os.path.join(BASE, "icon.ico"), os.path.join(BASE, "icon.png")):
        if os.path.exists(p):
            return p
    return None


# ------------------------------------------------------------------ background jobs
class FxButton(QPushButton):
    """Effect button that tells the window when the mouse is over it (to show its preview)."""
    hovered = Signal(int)
    left = Signal()

    def __init__(self, text, n):
        super().__init__(text)
        self.n = n

    def enterEvent(self, e):
        self.hovered.emit(self.n)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.left.emit()
        super().leaveEvent(e)


class FxPopup(QFrame):
    """Little floating card next to an effect button: example pictures + when to use it.
    It floats on top of the window, so nothing in the window moves when it appears."""

    def __init__(self, parent):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setObjectName("fxpopup")
        self.setStyleSheet("#fxpopup { background: #ffffff; border: 2px solid " + ACCENT + "; border-radius: 10px; }"
                           " QLabel { color: #333; background: transparent; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)
        self.title = QLabel()
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.pics = []
        for _ in range(4):
            lb = QLabel()
            lb.setFixedSize(104, 122)
            lb.setScaledContents(True)
            row.addWidget(lb)
            self.pics.append(lb)
        row.addStretch(1)
        lay.addLayout(row)

    def show_for(self, button, key):
        from . import expr
        label, moves, desc = expr.PRESETS[key]
        shown = 0
        for j, lb in enumerate(self.pics):
            p = os.path.join(BASE, "assets", "fx", f"{key}_{j}.jpg")
            if j < len(moves) and os.path.exists(p):
                lb.setPixmap(QPixmap(p))
                lb.setVisible(True)
                shown += 1
            else:
                lb.clear()
                lb.setVisible(False)
        many = len(moves) > 1
        self.title.setText(f"<b>{label}</b><br>{desc or ''}" +
                           ("<br><span style='color:#888'>(그림 중 하나가 그 장면에 붙어요)</span>" if many else ""))
        self.title.setFixedWidth(max(1, shown) * 110 - 6 if shown else 240)
        self.adjustSize()
        # below the button; above it if there's no room. Never over the button itself.
        g = button.mapToGlobal(button.rect().bottomLeft())
        top = button.mapToGlobal(button.rect().topLeft())
        scr = (button.screen() or QApplication.primaryScreen()).availableGeometry()
        w, h = self.width(), self.height()
        x = min(max(scr.left() + 4, g.x()), scr.right() - w - 4)
        y = g.y() + 6
        if y + h > scr.bottom() - 4:
            y = top.y() - h - 6
        self.move(x, max(scr.top() + 4, y))
        self.show()
        self.raise_()


class ThumbSignals(QObject):
    done = Signal(str, str, object)   # path, thumb path, clip info (or error str)


class ThumbJob(QRunnable):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.sig = ThumbSignals()

    def run(self):
        try:
            c = ffm.probe(self.path)
            try:
                orient.check(c, fast=True)   # spot footage filmed sideways
            except Exception:
                pass
            key = re.sub(r"[^0-9A-Za-z_]", "_", os.path.abspath(self.path))[-120:] + ".jpg"
            out = os.path.join(THUMB_DIR, key)
            if not os.path.exists(out):
                ffm.run(["-ss", f"{min(1.0, c.duration / 3):.2f}", "-i", self.path, "-frames:v", "1",
                         "-vf", "scale=-2:200", out])
            self.sig.done.emit(self.path, out, c)
        except Exception as e:
            self.sig.done.emit(self.path, "", str(e))


class MakeWorker(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs

        self.stop = False

    def run(self):
        try:
            info = editor.make_vlog(progress=lambda f, m: self.progress.emit(f, m),
                                    cancel=lambda: self.stop, **self.kwargs)
            self.finished_ok.emit(info)
        except editor.Cancelled:
            self.failed.emit("__cancelled__")
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e)[-1500:])


class MusicPreview(QThread):
    ready = Signal(str)

    def __init__(self, choice):
        super().__init__()
        self.choice = choice

    def run(self):
        if self.choice in music.MOODS:
            path = os.path.join(WORK_DIR, f"미리듣기_{self.choice}.wav")
            if not os.path.exists(path):
                st, _ = music.generate(self.choice, 30, seed=1)
                music.write_wav(path, st)
        elif str(self.choice).startswith("lib:"):
            import numpy as np
            from . import musiclib
            path = musiclib.pick(np.random.default_rng(), folder=self.choice[4:]) or ""
        else:
            path = os.path.join(BGM_DIR, self.choice)
        self.ready.emit(path)


# ------------------------------------------------------------------ clip list
class ClipList(QListWidget):
    files_dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setViewMode(QListWidget.IconMode)
        self.setIconSize(QSize(112, 200))
        self.setGridSize(QSize(140, 262))
        self.setResizeMode(QListWidget.Adjust)
        self.setMovement(QListWidget.Static)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setWordWrap(True)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)
        self.setSpacing(4)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        self.files_dropped.emit(paths_from_mime(e.mimeData()))
        e.acceptProposedAction()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.count() == 0:
            from PySide6.QtGui import QPainter
            p = QPainter(self.viewport())
            p.setPen(QColor("#a8968a"))
            f = QFont(self.font())
            f.setPointSize(13)
            p.setFont(f)
            p.drawText(self.viewport().rect(), Qt.AlignCenter,
                       "여기에 영상을 끌어다 놓으세요\n\n또는 탐색기에서 영상을 복사(Ctrl+C)하고\n이 창에서 Ctrl+V 로 붙여넣기")


def paths_from_mime(md):
    out = []
    if md.hasUrls():
        for u in md.urls():
            if u.isLocalFile():
                out.append(u.toLocalFile())
    elif md.hasText():
        for line in md.text().splitlines():
            line = line.strip().strip('"')
            if line.startswith("file:///"):
                line = QUrl(line).toLocalFile()
            if line and os.path.exists(line):
                out.append(line)
    return out


# ------------------------------------------------------------------ main window
class FaceScanWorker(QThread):
    progress = Signal(float, str)
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, paths):
        super().__init__()
        self.paths = paths
        self.stop = False

    def run(self):
        try:
            from . import faces
            self.done.emit(faces.scan(self.paths, lambda f, m: self.progress.emit(f, m), lambda: self.stop))
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e)[-800:])


class FacePicker(QDialog):
    """Two lists: faces kept / faces hidden. Clicking a face moves it to the other list.
    Kept faces can be remembered (next time they are kept without asking)."""

    def __init__(self, groups, parent=None):
        super().__init__(parent)
        self.setWindowTitle("얼굴 모자이크: 놔둘 사람 고르기")
        self.resize(900, 640)
        self.groups = {g["id"]: g for g in groups}
        lay = QVBoxLayout(self)
        tip = QLabel("얼굴을 누르면 반대쪽으로 옮겨져요. 같은 사람이 옆얼굴·마스크 때문에 두세 칸으로 나뉠 수 있으니, 그 칸들도 모두 놔둘 얼굴로 옮겨 주세요.\n"
                     "놔둘 얼굴에서 체크한 사람은 기억해서 다음부터 묻지 않아요.\n"
                     "멀리 작게 나오거나 잠깐 스친 얼굴은 못 가릴 수 있어요. 올리기 전에 한 번 확인해 주세요.")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        row = QHBoxLayout()
        self.keep = self._list()
        self.hide = self._list()
        for title, lst in (("놔둘 얼굴", self.keep), ("모자이크할 얼굴", self.hide)):
            col = QVBoxLayout()
            col.addWidget(QLabel(f"<b>{title}</b>"))
            col.addWidget(lst)
            row.addLayout(col)
        lay.addLayout(row)
        for g in groups:
            it = QListWidgetItem(QIcon(QPixmap(g["thumb"])), "기억함" if g["remembered"] else f"{g['n']}번 나옴")
            it.setData(Qt.UserRole, g["id"])
            (self.keep if g["remembered"] else self.hide).addItem(it)
            self._style(it, self.keep if g["remembered"] else self.hide, g["remembered"])
        self.keep.itemClicked.connect(self._keep_clicked)
        self.hide.itemClicked.connect(lambda it: self._move(it, self.hide, self.keep))
        bottom = QHBoxLayout()
        mem = QPushButton("기억한 얼굴 관리")
        mem.clicked.connect(self.manage)
        bottom.addWidget(mem)
        bottom.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("이대로 만들기")
        bb.button(QDialogButtonBox.Cancel).setText("취소")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bottom.addWidget(bb)
        lay.addLayout(bottom)

    def _list(self):
        lst = QListWidget()
        lst.setViewMode(QListWidget.IconMode)
        lst.setIconSize(QSize(96, 96))
        lst.setResizeMode(QListWidget.Adjust)
        lst.setMovement(QListWidget.Static)
        lst.setSpacing(6)
        return lst

    def _style(self, it, lst, checked=False):
        g = self.groups[it.data(Qt.UserRole)]
        if lst is self.keep:
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            it.setData(Qt.UserRole + 1, it.checkState())
            it.setText("기억함" if g["remembered"] else f"기억하기 · {g['n']}번")
            it.setToolTip("체크하면 얼굴 기억하기")
        else:
            it.setFlags(it.flags() & ~Qt.ItemIsUserCheckable)
            it.setData(Qt.CheckStateRole, None)
            it.setToolTip("")
            it.setText(f"{g['n']}번 나옴")

    def _keep_clicked(self, it):
        # a click on the little box only (re)sets 'remember'; a click on the face moves it
        if it.checkState() != it.data(Qt.UserRole + 1):
            it.setData(Qt.UserRole + 1, it.checkState())
            return
        self._move(it, self.keep, self.hide)

    def _move(self, it, src, dst):
        row = src.row(it)
        if row < 0:
            return
        src.takeItem(row)
        dst.addItem(it)
        self._style(it, dst, False)

    def result_groups(self):
        """(kept groups, hidden groups, kept groups to remember)"""
        keep, rem, hide = [], [], []
        for i in range(self.keep.count()):
            it = self.keep.item(i)
            g = self.groups[it.data(Qt.UserRole)]
            keep.append(g)
            if it.checkState() == Qt.Checked and not g["remembered"]:
                rem.append(g)
        for i in range(self.hide.count()):
            hide.append(self.groups[self.hide.item(i).data(Qt.UserRole)])
        return keep, hide, rem

    def manage(self):
        from . import faces
        d = QDialog(self)
        d.setWindowTitle("기억한 얼굴")
        d.resize(600, 420)
        lay = QVBoxLayout(d)
        lay.addWidget(QLabel("지울 얼굴을 고르고 '지우기'를 누르세요. 얼굴 정보는 이 컴퓨터에만 있어요."))
        lst = self._list()
        lst.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for fid, _e, thumb in faces.load_memory():
            it = QListWidgetItem(QIcon(QPixmap(thumb)), "")
            it.setData(Qt.UserRole, fid)
            lst.addItem(it)
        lay.addWidget(lst)
        btn = QPushButton("지우기")

        def rm():
            for it in lst.selectedItems():
                faces.forget(it.data(Qt.UserRole))
                lst.takeItem(lst.row(it))
        btn.clicked.connect(rm)
        lay.addWidget(btn)
        d.exec()


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VLog Maker")
        if icon_path():
            self.setWindowIcon(QIcon(icon_path()))
        self.resize(1280, 880)
        self.pool = QThreadPool.globalInstance()
        self.clips = {}       # path -> dict(clip, caption, item)
        self.pending = 0
        self.worker = None
        self.last = None
        self.player = None

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 14)
        head = QHBoxLayout()
        t = QLabel("VLog Maker")
        t.setObjectName("title")
        head.addWidget(t)
        sub = QLabel("영상을 넣고 버튼 하나만 누르면 알아서 편집해 드려요")
        sub.setObjectName("hint")
        head.addWidget(sub)
        head.addStretch()
        from . import updater
        self.ver_label = QLabel(f"버전 {updater.local_version()}")
        self.ver_label.setObjectName("hint")
        head.addWidget(self.ver_label)
        self.upd_btn = QPushButton("최신 버전 받기")
        self.upd_btn.setToolTip("새로 고친 버전이 있으면 받아서 바꿔요. 내 영상·음악·결과물은 그대로 둬요.")
        self.upd_btn.clicked.connect(self.update_app)
        self.upd_btn.setVisible(updater.configured() and not getattr(sys, "frozen", False))
        head.addWidget(self.upd_btn)
        outer.addLayout(head)

        split = QSplitter()
        outer.addWidget(split, 1)

        # ---- left: clips
        left = QGroupBox("① 영상 넣기")
        ll = QVBoxLayout(left)
        self.list = ClipList()
        self.list.files_dropped.connect(self.add_paths)
        self.list.itemSelectionChanged.connect(self.on_select)
        ll.addWidget(self.list, 1)
        row = QHBoxLayout()
        for label, fn in (("영상 파일 추가", self.pick_files), ("폴더 추가", self.pick_folder),
                          ("붙여넣기 (Ctrl+V)", self.paste), ("선택 빼기 (Del)", self.remove_selected),
                          ("모두 비우기", self.clear)):
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        ll.addLayout(row)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("옆으로 누운 영상은 골라서 돌려 주세요 (자동으로도 돌려요)"))
        row2.addStretch(1)
        for label, delta in (("왼쪽으로 돌리기", 270), ("오른쪽으로 돌리기", 90)):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, d=delta: self.rotate_selected(d))
            row2.addWidget(b)
        ll.addLayout(row2)
        cap = QHBoxLayout()
        cap.addWidget(QLabel("선택한 영상 자막"))
        self.caption = QLineEdit()
        self.caption.setPlaceholderText("영상을 고르고 자막을 적으세요. *별표*로 감싸면 강조돼요")
        self.caption.textEdited.connect(self.on_caption)
        cap.addWidget(self.caption, 1)
        ll.addLayout(cap)
        # per-clip effect (situation / emotion) — one click
        from . import expr
        from PySide6.QtWidgets import QButtonGroup, QGridLayout
        eh = QLabel("선택한 영상 연출 (영상 사진을 누르고 고르세요. 버튼에 마우스를 올리면 어떤 연출인지 보여요)")
        ll.addWidget(eh)
        grid = QGridLayout()
        grid.setSpacing(4)
        self.fx_group = QButtonGroup(self)
        self.fx_group.setExclusive(True)
        self.fx_keys = list(expr.PRESETS)
        for n, key in enumerate(self.fx_keys):
            b = FxButton(expr.PRESETS[key][0], n)
            b.hovered.connect(self.show_fx_preview)
            b.left.connect(self.hide_fx_preview)
            b.setObjectName("fxchoice")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.fx_group.addButton(b, n)
            grid.addWidget(b, n // 6, n % 6)
        self.fx_group.button(0).setChecked(True)
        self.fx_group.idClicked.connect(self.on_effect)
        ll.addLayout(grid)
        # what the effect looks like: a floating card next to the button the mouse is on
        self.fx_popup = FxPopup(self)
        self.count = QLabel("")
        self.count.setObjectName("hint")
        ll.addWidget(self.count)
        split.addWidget(left)

        # ---- right: settings
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)

        g2 = QGroupBox("② 스타일")
        f2 = QVBoxLayout(g2)
        self.style = ChoiceButtons(styles.list_styles())     # one click, not a drop-down
        i = self.style.findText("엄마취향")
        if i >= 0:
            self.style.setCurrentIndex(i)
        self.style_desc = QLabel()
        self.style_desc.setObjectName("hint")
        self.style_desc.setWordWrap(True)
        self.style.currentTextChanged.connect(self.on_style)
        f2.addWidget(self.style)
        f2.addWidget(self.style_desc)
        rl.addWidget(g2)

        g3 = QGroupBox("③ 제목과 음악")
        f3 = QFormLayout(g3)
        self.title = QLineEdit()
        self.title.setPlaceholderText("예) 메리 크리스마스")
        self.subtitle = QLineEdit()
        self.subtitle.setPlaceholderText("비우면 찍은 날짜")
        self.ending = QLineEdit()
        self.ending.setPlaceholderText("비우면 스타일 기본 문구")
        f3.addRow("제목", self.title)
        f3.addRow("작은 글씨", self.subtitle)
        f3.addRow("마지막 문구", self.ending)
        mrow = QHBoxLayout()
        self.music = QComboBox()
        self.fill_music()
        self.play_btn = QPushButton("▶ 미리듣기")
        self.play_btn.clicked.connect(self.preview)
        add_m = QPushButton("내 음악 추가")
        add_m.clicked.connect(self.add_music)
        mrow.addWidget(self.music, 1)
        mrow.addWidget(self.play_btn)
        mrow.addWidget(add_m)
        f3.addRow("배경음악", mrow)
        rl.addWidget(g3)

        g4 = QGroupBox("④ 옵션")
        f4 = QFormLayout(g4)
        self.aspect = QComboBox()
        for label, val in (("자동 (찍은 방향대로)", "auto"), ("세로 9:16 (쇼츠, 릴스)", "9:16"),
                           ("가로 16:9 (유튜브)", "16:9"), ("정사각 1:1", "1:1")):
            self.aspect.addItem(label, val)
        self.length = QComboBox()
        for label, val in (("자동", None), ("전부 (올린 영상 다 넣기)", "all"), ("10초", 10), ("15초", 15), ("20초", 20), ("30초", 30), ("1분", 60), ("1분 30초", 90), ("2분", 120),
                           ("3분", 180), ("5분", 300)):
            self.length.addItem(label, val)
        f4.addRow("화면 비율", self.aspect)
        f4.addRow("길이", self.length)
        chk = QHBoxLayout()
        from . import subs
        self.auto_subs = QCheckBox("말소리 자동 자막")
        self.subs_install = QPushButton("자동 자막 설치")
        self.subs_install.setToolTip("말소리 인식 부품(faster-whisper)을 이 컴퓨터에 설치해요. 몇 분 걸려요.")
        self.subs_install.clicked.connect(self.install_subs)
        self._refresh_subs()
        self.moments = QCheckBox("감성 자막")
        self.moments.setToolTip("날짜·시간·웃음·움직임을 보고 '오늘도 *별일 없이* 행복' 같은 자막을 자동으로 붙여요")
        self.moments.setChecked(True)
        self.cards = QCheckBox("날짜 카드")
        self.cards.setToolTip("날이 바뀔 때 폴라로이드 사진처럼 날짜를 보여줘요")
        self.cards.setChecked(True)
        self.chips = QCheckBox("시간 스티커")
        self.chips.setToolTip("오른쪽 위에 '오전 7:50' 같은 시간을 잠깐 붙여요")
        self.chips.setChecked(True)
        self.stamp = QCheckBox("날짜 도장")
        self.stamp.setToolTip("하루의 첫 장면에서 오른쪽 아래에 날짜를 잠깐 보여줘요")
        self.stamp.setChecked(False)
        self.slowmo = QCheckBox("슬로모션")
        self.slowmo.setChecked(True)
        self.cookie = QCheckBox("쿠키 영상")
        self.cookie.setChecked(True)
        for c in (self.auto_subs, self.subs_install, self.slowmo, self.cookie):
            chk.addWidget(c)
        f4.addRow(chk)
        self.autoplay = QCheckBox("완성되면 바로 재생")
        self.autoplay.setToolTip("영상이 다 만들어지면 자동으로 열어서 틀어줘요. 끄면 '완성 영상 보기' 버튼으로 열 수 있어요.")
        self.autoplay.setChecked(_pref("autoplay", True))
        self.autoplay.toggled.connect(lambda v: _set_pref("autoplay", bool(v)))
        self.mosaic = QCheckBox("얼굴 모자이크")
        self.mosaic.setToolTip("만들기 전에 영상 속 얼굴을 보여 드려요. 놔둘 사람만 고르면 나머지 얼굴은 가려요.")
        chk3_extra = self.mosaic
        chk2 = QHBoxLayout()
        for c in (self.moments, self.cards, self.chips, self.stamp, self.autoplay):
            chk2.addWidget(c)
        chk2.addStretch(1)
        f4.addRow(chk2)
        # AI editor (Claude): optional, needs an API key; logs every decision with its reason
        chk3 = QHBoxLayout()
        self.ai = QCheckBox("AI 편집자 (Claude)")
        self.ai.setToolTip("장면 사진과 말소리를 Claude가 보고 상황에 맞는 자막을 골라요. 고른 이유는 작업/AI편집기록 에 남아요.\n"
                           "API 키가 필요하고 영상 하나에 몇십~몇백 원이 들어요. 실패하면 평소 방식으로 만들어요.")
        self.ai.setChecked(False)
        self.ai_key_btn = QPushButton("AI 키 넣기")
        self.ai_key_btn.clicked.connect(self.set_ai_key)
        chk3.addWidget(self.ai)
        chk3.addWidget(self.ai_key_btn)
        chk3.addWidget(chk3_extra)
        chk3.addStretch(1)
        f4.addRow(chk3)
        self.learn_note = QLabel("")
        self.learn_note.setObjectName("hint")
        self.learn_note.setWordWrap(True)
        f4.addRow(self.learn_note)
        self.refresh_learn_note()
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("비우면 매번 다른 편집")
        f4.addRow("편집 번호", self.seed)
        rl.addWidget(g4)

        self.go = QPushButton("브이로그 만들기")
        self.go.setObjectName("go")
        self.go.clicked.connect(self.make)
        gorow = QHBoxLayout()
        gorow.addWidget(self.go, 1)
        self.stop_btn = QPushButton("멈추기")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setMinimumHeight(52)
        self.stop_btn.clicked.connect(self.stop)
        gorow.addWidget(self.stop_btn)
        rl.addLayout(gorow)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.status = QLabel("")
        self.status.setObjectName("hint")
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(44)
        self.bar.setFixedHeight(12)
        rl.addWidget(self.bar)
        rl.addWidget(self.status)

        res = QHBoxLayout()
        self.open_btn = QPushButton("완성 영상 보기")
        self.open_btn.clicked.connect(self.open_result)
        self.folder_btn = QPushButton("결과 폴더 열기")
        self.folder_btn.clicked.connect(lambda: open_path(OUT_DIR))
        self.again_btn = QPushButton("다른 버전 만들기")
        self.again_btn.clicked.connect(self.again)
        for b in (self.open_btn, self.again_btn):
            b.setEnabled(False)
        for b in (self.open_btn, self.folder_btn, self.again_btn):
            res.addWidget(b)
        rl.addLayout(res)
        rl.addStretch()
        split.addWidget(right)
        split.setSizes([780, 480])
        self.on_style(self.style.currentText())

        QShortcut(QKeySequence.Paste, self, activated=self.paste)
        QShortcut(QKeySequence.Delete, self.list, activated=self.remove_selected)
        self.setAcceptDrops(True)
        self.update_count()

    # ---- drag & drop anywhere on the window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths(paths_from_mime(e.mimeData()))

    # ---- clips
    def add_paths(self, paths):
        files = ffm.collect_inputs(paths)
        new = 0
        for f in files:
            k = os.path.abspath(f)
            if k in self.clips:
                continue
            item = QListWidgetItem(os.path.basename(f) + "\n읽는 중...")
            item.setData(Qt.UserRole, k)
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self.list.addItem(item)
            self.clips[k] = dict(clip=None, caption="", item=item, effect="auto")
            job = ThumbJob(k)
            job.sig.done.connect(self.on_thumb)
            self.pool.start(job)
            self.pending += 1
            new += 1
        if paths and not new and not files:
            self.status.setText("넣은 것 중에 영상 파일이 없어요.")
        self.update_count()

    def on_thumb(self, path, thumb, info):
        self.pending = max(0, self.pending - 1)
        d = self.clips.get(path)
        if not d:
            return
        item = d["item"]
        if isinstance(info, str):
            item.setText(os.path.basename(path) + "\n(읽을 수 없음)")
            item.setForeground(QColor("#b3261e"))
            d["bad"] = True
            return
        d["clip"] = info
        d["thumb"] = thumb
        self.set_icon(path)
        self.refresh_item(path)
        if self.pending == 0 or len(self.clips) < 60:
            self.sort_items()
        self.update_count()

    def set_icon(self, path):
        d = self.clips[path]
        if not d.get("thumb") or not d.get("clip"):
            return
        pm = QPixmap(d["thumb"])
        deg = getattr(d["clip"], "fix_rot", 0)
        if deg:
            from PySide6.QtGui import QTransform
            pm = pm.transformed(QTransform().rotate(deg), Qt.SmoothTransformation)
        d["item"].setIcon(QIcon(pm))

    def rotate_selected(self, delta):
        its = self.list.selectedItems()
        if not its:
            self.status.setText("돌릴 영상을 먼저 골라 주세요.")
            return
        for it in its:
            k = it.data(Qt.UserRole)
            d = self.clips.get(k)
            if not d or not d.get("clip"):
                continue
            deg = (getattr(d["clip"], "fix_rot", 0) + delta) % 360
            orient.set_manual(k, deg)
            orient.apply(d["clip"], deg)
            self.set_icon(k)
        self.status.setText(f"{len(its)}개 영상의 방향을 바꿨어요. 만들 때 이 방향으로 써요.")

    def refresh_item(self, path):
        d = self.clips[path]
        c = d["clip"]
        if not c:
            return
        cap = f"\n💬 {d['caption']}" if d["caption"] else ""
        from . import expr
        if d.get("effect", "auto") != "auto":
            cap += f"\n🎬 {expr.PRESETS[d['effect']][0]}"
        slow = " · 슬로" if c.is_slowmo_source else ""
        d["item"].setText(f"{c.time:%m/%d %H:%M}\n{c.duration:.0f}초{slow}{cap}")
        d["item"].setToolTip(path)

    def sort_items(self):
        rows = []
        while self.list.count():
            rows.append(self.list.takeItem(0))
        rows.sort(key=lambda it: (self.clips[it.data(Qt.UserRole)]["clip"].time
                                  if self.clips[it.data(Qt.UserRole)]["clip"] else dt.datetime.max))
        for it in rows:
            self.list.addItem(it)

    def update_count(self):
        ok = [d["clip"] for d in self.clips.values() if d["clip"]]
        total = sum(c.duration for c in ok)
        h, rem = divmod(int(total), 3600)
        tot = (f"{h}시간 " if h else "") + f"{rem // 60}분 {rem % 60}초"
        more = f" · 읽는 중 {self.pending}개 남음" if self.pending else " · 찍은 시간 순서로 정렬돼요"
        tip = " · 영상이 많으면 좋은 장면이 있는 영상만 기간 전체에서 고르게 골라요" if len(ok) > 40 else ""
        self.count.setText(f"영상 {len(ok)}개 · 총 {tot}{more}{tip}" if ok or self.pending else "")

    def pick_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "영상 고르기", os.path.expanduser("~"),
                                             "영상 (*.mp4 *.mov *.m4v *.mkv *.avi *.3gp *.mts *.webm)")
        self.add_paths(fs)

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "영상이 든 폴더 고르기", os.path.expanduser("~"))
        if d:
            self.add_paths([d])

    def paste(self):
        if self.focusWidget() in (self.title, self.subtitle, self.ending, self.caption, self.seed):
            self.focusWidget().paste()
            return
        ps = paths_from_mime(QApplication.clipboard().mimeData())
        if not ps:
            self.status.setText("붙여넣을 영상이 없어요. 탐색기에서 영상 파일을 복사(Ctrl+C)한 뒤 다시 해보세요.")
            return
        self.add_paths(ps)

    def remove_selected(self):
        for it in self.list.selectedItems():
            self.clips.pop(it.data(Qt.UserRole), None)
            self.list.takeItem(self.list.row(it))
        self.update_count()

    def clear(self):
        self.list.clear()
        self.clips.clear()
        self.caption.clear()
        self.update_count()

    def on_select(self):
        its = self.list.selectedItems()
        if its:
            keys = {self.clips[it.data(Qt.UserRole)].get("effect", "auto") for it in its}
            k = keys.pop() if len(keys) == 1 else None
            self.fx_group.setExclusive(False)
            for n, key in enumerate(self.fx_keys):
                self.fx_group.button(n).setChecked(key == k)
            self.fx_group.setExclusive(True)
        if len(its) == 1:
            self.caption.setEnabled(True)
            self.caption.setText(self.clips[its[0].data(Qt.UserRole)]["caption"])
        else:
            self.caption.setText("")
            self.caption.setEnabled(len(its) == 1)

    def show_fx_preview(self, n):
        if n is None or n < 0 or n >= len(self.fx_keys):
            return
        b = self.fx_group.button(n)
        if b is None or not b.isVisible():
            return
        self.fx_popup.show_for(b, self.fx_keys[n])

    def hide_fx_preview(self):
        self.fx_popup.hide()

    def on_effect(self, n):
        its = self.list.selectedItems()
        if not its:
            self.status.setText("먼저 왼쪽에서 영상 사진을 눌러 고른 다음 연출을 고르세요.")
            self.fx_group.button(0).setChecked(True)
            return
        key = self.fx_keys[n]
        for it in its:
            k = it.data(Qt.UserRole)
            self.clips[k]["effect"] = key
            self.refresh_item(k)
        from . import expr
        self.status.setText(f"{len(its)}개 영상에 '{expr.PRESETS[key][0]}' 연출을 골랐어요.")

    def on_caption(self, text):
        its = self.list.selectedItems()
        if len(its) == 1:
            k = its[0].data(Qt.UserRole)
            self.clips[k]["caption"] = text
            self.refresh_item(k)

    # ---- style & music
    def on_style(self, name):
        try:
            st = styles.load(name)
            self.style_desc.setText(st.get("description", ""))
            if hasattr(self, "cards"):         # options follow the style's own defaults
                self.cards.setChecked(bool(st.get("date_cards", True)))
                self.chips.setChecked(bool(st.get("time_chips", True)))
                self.stamp.setChecked(bool(st.get("date_stamp", False)))
                self.moments.setChecked(bool(st.get("moments", True)))
                self.cookie.setChecked(bool(st.get("cookie", True)))
        except Exception as e:
            self.style_desc.setText(str(e))

    def fill_music(self, select=None):
        self.music.clear()
        from . import musiclib
        lib = musiclib.folders()
        self.music.addItem("🎲 자동 (음악 폴더에서 분위기 맞춰 고르기)" if lib else "🎲 자동 (계절과 시간대에 맞게)", "auto")
        for folder, n in lib:
            self.music.addItem(f"🎼 음악 폴더 · {folder} ({n}곡)", "lib:" + folder)
        for k, v in music.MOODS.items():
            self.music.addItem("🎵 " + v["label"], k)
        for f in music.list_user_music(BGM_DIR):
            self.music.addItem("📁 " + f, f)
        self.music.addItem("음악 없이", "none")
        if select:
            i = self.music.findData(select)
            if i >= 0:
                self.music.setCurrentIndex(i)

    def add_music(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "음악 고르기", os.path.expanduser("~"),
                                             "음악 (*.mp3 *.m4a *.wav *.aac *.flac *.ogg)")
        import shutil
        for f in fs:
            shutil.copy2(f, os.path.join(BGM_DIR, os.path.basename(f)))
        if fs:
            self.fill_music(os.path.basename(fs[0]))

    def preview(self):
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        if self.player and self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.stop()
            self.play_btn.setText("▶ 미리듣기")
            return
        choice = self.music.currentData()
        if choice in ("auto", "none"):
            self.status.setText("미리듣기는 분위기나 음악 파일을 골랐을 때 돼요.")
            return
        self.play_btn.setText("준비 중...")
        self._prev = MusicPreview(choice)

        def ready(path):
            if not self.player:
                self.player = QMediaPlayer(self)
                self.audio = QAudioOutput(self)
                self.audio.setVolume(0.8)
                self.player.setAudioOutput(self.audio)
            self.player.setSource(QUrl.fromLocalFile(path))
            self.player.play()
            self.play_btn.setText("■ 멈추기")

        self._prev.ready.connect(ready)
        self._prev.start()

    # ---- making
    def collect(self):
        ok = [(k, d) for k, d in self.clips.items() if d["clip"]]
        ok.sort(key=lambda kd: kd[1]["clip"].time)
        caps = {d["clip"].name: d["caption"] for k, d in ok if d["caption"].strip()}
        cap_file = None
        if caps:
            cap_file = os.path.join(WORK_DIR, "자막_최근.txt")
            with open(cap_file, "w", encoding="utf-8") as f:
                for n, c in caps.items():
                    f.write(f"{n} | {c}\n")
        name = re.sub(r'[<>:"/\\|?*]', "_", self.title.text().strip() or "브이로그").replace(" ", "_")[:30]
        out = os.path.join(OUT_DIR, f"{dt.datetime.now():%Y%m%d_%H%M%S}_{name}.mp4")
        seed = self.seed.text().strip()
        return dict(inputs=[k for k, _ in ok], out_path=out,
                    title=self.title.text().strip() or None,
                    subtitle=self.subtitle.text().strip() or None,
                    style=self.style.currentText(), music_choice=self.music.currentData(),
                    aspect=self.aspect.currentData(), length=self.length.currentData(),
                    seed=int(seed) if seed.isdigit() else None, captions_file=cap_file,
                    auto_subs=self.auto_subs.isChecked(), date_stamp=self.stamp.isChecked(),
                    time_chips=self.chips.isChecked(), date_cards=self.cards.isChecked(),
                    moments_on=self.moments.isChecked(),
                    slowmo=self.slowmo.isChecked(), cookie=self.cookie.isChecked(),
                    ending_text=self.ending.text().strip() or None,
                    effects={k: d.get("effect", "auto") for k, d in ok if d.get("effect", "auto") != "auto"},
                    ai_editor=self.ai.isChecked())

    def make(self):
        if self.worker and self.worker.isRunning():
            return
        kw = self.collect()
        if not kw["inputs"]:
            QMessageBox.information(self, "VLog Maker", "먼저 영상을 넣어주세요.")
            return
        if self.mosaic.isChecked() and "mosaic" not in kw:
            self.go.setEnabled(False)
            self.status.setText("영상 속 얼굴 찾는 중...")
            self.t0 = time.time()
            self.scan_worker = FaceScanWorker(kw["inputs"])
            self.scan_worker.progress.connect(self.on_progress)
            self.scan_worker.failed.connect(self.fail)
            self.scan_worker.done.connect(lambda groups: self._picked(kw, groups))
            self.scan_worker.start()
            return
        self._start(kw)

    def _picked(self, kw, groups):
        self.go.setEnabled(True)
        if not groups:
            self.status.setText("얼굴이 또렷하게 나온 장면이 없어요. 모자이크 없이 만들어요.")
            kw["mosaic"] = None
            self._start(kw)
            return
        dlg = FacePicker(groups, self)
        if dlg.exec() != QDialog.Accepted:
            self.status.setText("취소했어요.")
            self.bar.setValue(0)
            return
        keep, hide, rem = dlg.result_groups()
        from . import faces
        if rem:
            faces.remember(rem)
        mem = [e for _i, e, _t in faces.load_memory()]
        import numpy as np
        ke = [g["embs"] for g in keep] + mem
        kw["mosaic"] = dict(keep=np.concatenate(ke) if ke else np.zeros((0, 128), np.float32),
                            drop=np.concatenate([g["embs"] for g in hide]) if hide else np.zeros((0, 128), np.float32))
        self._start(kw)

    def _start(self, kw):
        self.go.setEnabled(False)
        self.again_btn.setEnabled(False)
        self.bar.setValue(0)
        self.status.setText("시작해요...")
        self.worker = MakeWorker(kw)
        self.t0 = time.time()
        self.stop_btn.setEnabled(True)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.done)
        self.worker.failed.connect(self.fail)
        self.worker.start()

    def on_progress(self, f, m):
        self.bar.setValue(int(f * 1000))
        el = time.time() - self.t0
        eta = ""
        if f > 0.15 and el > 20 and "남음" not in m and "곧 끝나요" not in m:
            left = el * (1 - f) / f
            eta = f"  (약 {int(left // 60) + 1}분 남음)" if left > 60 else "  (곧 끝나요)"
        self.status.setText(m + eta)

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            self.stop_btn.setEnabled(False)
            self.status.setText("멈추는 중... (지금 하던 장면까지만 마치고 멈춰요)")

    def update_app(self):
        from . import updater
        self.upd_btn.setEnabled(False)
        self.upd_btn.setText("확인 중...")
        QApplication.processEvents()
        try:
            newer, loc, rem = updater.check()
        except Exception as e:
            self.upd_btn.setEnabled(True)
            self.upd_btn.setText("최신 버전 받기")
            QMessageBox.warning(self, "VLog Maker", f"인터넷에서 새 버전을 확인하지 못했어요.\n\n{e}")
            return
        if not newer:
            self.upd_btn.setEnabled(True)
            self.upd_btn.setText("최신 버전 받기")
            QMessageBox.information(self, "VLog Maker", f"이미 최신 버전이에요. (버전 {loc})")
            return
        if QMessageBox.question(self, "VLog Maker",
                                f"새 버전 {rem} 이 있어요. (지금 {loc})\n받아서 바꿀까요? 끝나면 프로그램이 다시 켜져요.\n"
                                "내 영상, 음악, 결과물은 그대로 둬요.") != QMessageBox.Yes:
            self.upd_btn.setEnabled(True)
            self.upd_btn.setText("최신 버전 받기")
            return
        self.upd_btn.setText("받는 중...")

        class Job(QThread):
            prog = Signal(int, int)
            done = Signal(object)

            def run(self):
                try:
                    self.done.emit(updater.apply(lambda g, t: self.prog.emit(g, t)))
                except Exception as e:
                    self.done.emit(e)

        job = Job(self)
        job.prog.connect(lambda g, t: self.status.setText(
            f"새 버전 받는 중... {g / 1e6:.1f}MB" + (f" / {t / 1e6:.1f}MB" if t else "")))

        def finished(res):
            if isinstance(res, Exception):
                self.upd_btn.setEnabled(True)
                self.upd_btn.setText("최신 버전 받기")
                QMessageBox.warning(self, "VLog Maker", f"업데이트 중 문제가 생겼어요.\n\n{res}")
                return
            if res:      # new parts needed
                self.status.setText("새 부품을 설치하는 중이에요... (몇 분 걸릴 수 있어요)")
                from PySide6.QtCore import QProcess
                py = sys.executable
                if os.path.basename(py).lower() == "pythonw.exe" and os.path.exists(
                        os.path.join(os.path.dirname(py), "python.exe")):
                    py = os.path.join(os.path.dirname(py), "python.exe")
                proc = QProcess(self)
                proc.finished.connect(lambda *_: self._restart())
                proc.start(py, ["-m", "pip", "install", "-r", os.path.join(BASE, "requirements.txt")])
                self._pip_upd = proc
            else:
                self._restart()
        job.done.connect(finished)
        job.start()
        self._upd_job = job

    def _restart(self):
        from PySide6.QtCore import QProcess
        QMessageBox.information(self, "VLog Maker", "업데이트 끝! 프로그램을 다시 켤게요.")
        script = os.path.join(BASE, "VLog Maker.pyw")
        QProcess.startDetached(sys.executable, [script], BASE)
        QApplication.quit()

    def _refresh_subs(self):
        import importlib
        import site
        from . import subs
        try:  # pip may have fallen back to the per-user folder, which did not exist at start
            site.addsitedir(site.getusersitepackages())
        except Exception:
            pass
        importlib.invalidate_caches()
        ok = subs.available()
        self.auto_subs.setEnabled(ok)
        self.auto_subs.setToolTip("" if ok else "오른쪽 '자동 자막 설치' 버튼을 한 번 누르면 쓸 수 있어요")
        self.subs_install.setVisible(not ok)

    def set_ai_key(self):
        from PySide6.QtWidgets import QInputDialog, QLineEdit as _LE
        from . import ai_editor
        key, ok = QInputDialog.getText(self, "AI 키", "Claude API 키를 붙여넣으세요 (sk-ant-...).\n이 컴퓨터의 작업 폴더에만 저장돼요.",
                                       _LE.Password)
        if ok and key.strip():
            ai_editor.save_key(key)
            self.ai.setChecked(True)
            self.status.setText("AI 키를 저장했어요.")

    def refresh_learn_note(self):
        from . import ai_editor
        v, n = ai_editor.log_stats()
        if not v:
            self.learn_note.setText("")
        elif ai_editor.ready_to_learn():
            self.learn_note.setText(f"✨ AI 편집 기록이 충분히 쌓였어요 (영상 {v}개, 장면 {n}개). "
                                    "Claude에게 '이제 규칙으로 만들자'고 말해 주세요.")
        else:
            self.learn_note.setText(f"AI 편집 기록: 영상 {v}개, 장면 {n}개 "
                                    f"(영상 {ai_editor.READY_VIDEOS}개, 장면 {ai_editor.READY_SHOTS}개쯤 쌓이면 알려드려요)")

    def install_subs(self):
        from PySide6.QtCore import QProcess
        py = sys.executable
        if os.path.basename(py).lower() == "pythonw.exe":
            alt = os.path.join(os.path.dirname(py), "python.exe")
            py = alt if os.path.exists(alt) else py
        if getattr(sys, "frozen", False):
            QMessageBox.information(self, "VLog Maker",
                                    "exe 버전에서는 설치할 수 없어요. 폴더의 '자동자막_설치.bat' 을 실행한 뒤 exe 를 다시 만들어 주세요.")
            return
        self.subs_install.setEnabled(False)
        self.subs_install.setText("설치 중...")
        self.status.setText("자동 자막 부품을 설치하는 중이에요. 인터넷 속도에 따라 몇 분 걸려요.")
        self._pip_out = []
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(
            lambda: self._pip_out.append(bytes(proc.readAllStandardOutput()).decode("utf-8", "replace")))

        def finished(code, _status):
            self.subs_install.setEnabled(True)
            self.subs_install.setText("자동 자막 설치")
            self._refresh_subs()
            if code == 0 and self.auto_subs.isEnabled():
                self.auto_subs.setChecked(True)
                self.status.setText("자동 자막 설치 끝! 처음 만들 때 인식 모델(약 500MB)을 한 번 내려받아요.")
            else:
                log = "".join(self._pip_out)[-1500:]
                self.status.setText("자동 자막 설치에 실패했어요.")
                QMessageBox.warning(self, "VLog Maker", "자동 자막 설치에 실패했어요.\n\n" + log)
        proc.finished.connect(finished)
        proc.start(py, ["-m", "pip", "install", "faster-whisper"])
        self._pip_proc = proc

    def done(self, info):
        self.refresh_learn_note()
        self.last = info
        self.stop_btn.setEnabled(False)
        self.go.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.again_btn.setEnabled(True)
        self.bar.setValue(1000)
        m, s = divmod(int(info["render_sec"]), 60)
        drop = info.get("dropped") or []
        used = info.get("used_clips")
        usage = (f"영상 {used}/{info['source_clips'] + len([d for d in drop if d[1] == '읽을 수 없는 파일'])}개 사용"
                 if used is not None else "")
        if drop:
            names = ", ".join(f"{n} ({r})" for n, r in drop[:6]) + (f" 외 {len(drop) - 6}개" if len(drop) > 6 else "")
            usage += f" · 빠진 영상: {names}"
        self.status.setText(f"완성! {info['length_sec']}초 · {usage} · 음악: {info['music']} · 편집 번호 {info['seed']}"
                            f" · 걸린 시간 {m}분 {s}초"
                            + (f" · {info['subs_note']}" if info.get("subs_note") else "")
                            + (f"\n{info['quality']['summary']}" if (info.get("quality") or {}).get("summary") else "")
                            + f"\n{info['output']}")
        if self.autoplay.isChecked():
            self.open_result()
        if str(info.get("subs_note") or "").startswith("자동 자막 실패"):
            QMessageBox.information(self, "VLog Maker",
                                    "영상은 완성됐는데 자동 자막은 실패했어요.\n\n" + info["subs_note"][:800]
                                    + "\n\n자세한 내용: 작업\\자동자막_오류.txt")

    def fail(self, msg):
        self.go.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if msg == "__cancelled__":
            self.status.setText("멈췄어요. 분석한 내용은 기억해 둬서 다시 누르면 더 빨라요.")
            self.bar.setValue(0)
            return
        self.status.setText("문제가 생겼어요.")
        QMessageBox.warning(self, "VLog Maker", "편집 중에 문제가 생겼어요.\n\n" + msg)

    def open_result(self):
        if self.last:
            open_path(self.last["output"])

    def again(self):
        self.seed.clear()
        self.make()


_PREFS = os.path.join(WORK_DIR, "앱설정.json")


def _pref(key, default):
    try:
        with open(_PREFS, encoding="utf-8") as f:
            return json.load(f).get(key, default)
    except Exception:
        return default


def _set_pref(key, value):
    try:
        try:
            with open(_PREFS, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            d = {}
        d[key] = value
        os.makedirs(WORK_DIR, exist_ok=True)
        with open(_PREFS, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
    except Exception:
        pass


def open_path(p):
    try:
        if sys.platform == "win32":
            os.startfile(p)
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", p])
    except Exception:
        pass


def main():
    try:
        from . import updater
        updater.cleanup()      # leftovers of renamed / removed files
    except Exception:
        pass
    if sys.platform == "win32":   # program renamed: swap the old desktop icon for the new one
        try:
            desk = os.path.join(os.path.expanduser("~"), "Desktop")
            import ctypes.wintypes
            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buf) == 0:
                desk = buf.value
            if os.path.exists(os.path.join(desk, "브이로그 메이커.lnk")) and \
                    not os.path.exists(os.path.join(desk, "VLog Maker.lnk")):
                import runpy
                runpy.run_path(os.path.join(BASE, "make_shortcut.py"), run_name="__main__")
        except Exception:
            pass
    if sys.platform == "win32":
        try:  # own taskbar icon instead of python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("vlogmaker.app")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("VLog Maker")
    from PySide6.QtGui import QFontDatabase
    from .paths import FONT_DIR
    QFontDatabase.addApplicationFont(os.path.join(FONT_DIR, "GowunDodum-Regular.ttf"))
    app.setStyleSheet(QSS)
    w = Main()
    w.show()
    if len(sys.argv) > 1:   # files dropped onto the exe / shortcut
        w.add_paths(sys.argv[1:])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
