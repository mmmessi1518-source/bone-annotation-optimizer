"""Preview and export the training labels from a saved Labelme document."""
from pathlib import Path
import math

from PIL import Image
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QFileDialog, QGraphicsScene,
    QGraphicsView, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPlainTextEdit, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .annotation_io import COLORS, NAMES
from .service import load_training_mask, palette_bytes, save_training_mask
from .gui import Worker


class MaskView(QGraphicsView):
    """Paint the visible source rectangle; keep the graphics buffer viewport-sized."""
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(self.ScrollHandDrag)
        self.setTransformationAnchor(self.AnchorUnderMouse)
        self.setMinimumSize(420, 260)
        self.photo = self.indices = self.overview = None
        self.colors, self.mode, self.opacity = COLORS, 'color', 0.5

    def set_data(self, data):
        self.photo = self.indices = self.overview = None
        if data:
            annotation, mask, self.overview = data
            self.photo = annotation.image
            self.indices = Image.fromarray(mask)
            self.setSceneRect(0, 0, *annotation.size)
            self.fit()
        self.viewport().update()

    def fit(self):
        if self.photo:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        if self.photo:
            factor = 1.25 if event.angleDelta().y() > 0 else 0.8
            if 0.003 <= self.transform().m11() * factor <= 32:
                self.scale(factor, factor)
        event.accept()

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor('#dae1e7'))
        if self.photo is None:
            return
        area = rect.intersected(self.sceneRect()).toAlignedRect()
        if area.isEmpty():
            return
        x, y, w, h = area.x(), area.y(), area.width(), area.height()
        zoom = self.transform().m11()
        size = (max(1, min(w, math.ceil(w * zoom))), max(1, min(h, math.ceil(h * zoom))))
        photo, indices = self.photo, self.indices
        if zoom <= self.overview[0].width / photo.width:
            photo, indices = self.overview
        sx, sy = photo.width / self.photo.width, photo.height / self.photo.height
        box = (x*sx, y*sy, min(photo.width, (x+w)*sx), min(photo.height, (y+h)*sy))
        sampled = indices.resize(size, Image.Resampling.NEAREST, box=box)
        if self.mode == 'gray':
            img = sampled.convert('RGB')
        else:
            sampled.putpalette(palette_bytes(self.colors))
            img = sampled.convert('RGB')
            if self.mode == 'overlay':
                img = Image.blend(photo.resize(size, Image.Resampling.BILINEAR, box=box), img, self.opacity)
        raw = img.tobytes()
        painter.drawImage(QRectF(area), QImage(raw, *img.size, 3*img.width, QImage.Format_RGB888))


def preview_data(path, image_root):
    annotation, mask = load_training_mask(path, image_root)
    w, h = annotation.size
    ratio = min(1, 1600/w, 1200/h)
    size = max(1, round(w*ratio)), max(1, round(h*ratio))
    overview = (annotation.image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2),
                Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    return annotation, mask, overview


class MaskDialog(QDialog):
    def __init__(self, parent, initial=None):
        super().__init__(parent)
        self.settings = parent.settings
        self.image_root = parent.image_root.text().strip() or None
        self.worker = self.data = None
        self.colors = {}
        self.inputs, self.swatches = {}, {}
        self.setWindowTitle('从优化 JSON 生成训练 PNG')
        self.resize(1150, 740)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        layout.addLayout(row, 1)
        left = QWidget()
        left.setMaximumWidth(330)
        left_layout = QVBoxLayout(left)
        row.addWidget(left)
        self.files = QListWidget()
        self.files.currentRowChanged.connect(self.refresh)
        for title, slot in [('添加优化 JSON…', self.choose_files), ('导入文件夹…', self.choose_folder)]:
            button = QPushButton(title)
            button.clicked.connect(slot)
            left_layout.addWidget(button)
        left_layout.addWidget(self.files, 1)
        left_layout.addWidget(QLabel('训练编号与显示颜色'))
        grid = QGridLayout()
        left_layout.addLayout(grid)
        for row_idx, (value, label) in enumerate(NAMES.items()):
            default = QColor(*COLORS[value])
            color = QColor(str(self.settings.value(f'palette/{value}', default.name())))
            color = color if color.isValid() else default
            self.colors[value] = color.getRgb()[:3]
            field, swatch = QLineEdit(color.name().upper()), QPushButton()
            field.setMaxLength(7)
            field.setAccessibleName(label + ' 十六进制色号')
            field.editingFinished.connect(lambda v=value: self.apply_color(v))
            swatch.setFixedWidth(36)
            swatch.setAccessibleName('选择 ' + label + ' 颜色')
            swatch.clicked.connect(lambda _, v=value: self.choose_color(v))
            self.inputs[value], self.swatches[value] = field, swatch
            grid.addWidget(QLabel(f'{value}   {label}'), row_idx, 0)
            grid.addWidget(field, row_idx, 1)
            grid.addWidget(swatch, row_idx, 2)
            self.update_swatch(value)
        self.encoding = QComboBox()
        self.encoding.addItem('彩色索引 PNG（P）', 'P')
        self.encoding.addItem('灰度类别 PNG（L）', 'L')
        self.encoding.setCurrentIndex(max(0, self.encoding.findData(self.settings.value('png_encoding', 'P'))))
        self.encoding.currentIndexChanged.connect(
            lambda: self.settings.setValue('png_encoding', self.encoding.currentData()))
        left_layout.addWidget(QLabel('每个文件导出一张训练 PNG'))
        left_layout.addWidget(self.encoding)
        right = QVBoxLayout()
        row.addLayout(right, 1)
        bar = QHBoxLayout()
        right.addLayout(bar)
        self.mode = QComboBox()
        for title, key in [('类别配色', 'color'), ('叠加原图', 'overlay'), ('原始编号灰度', 'gray')]:
            self.mode.addItem(title, key)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setAccessibleName('掩膜不透明度')
        self.opacity_label = QLabel()
        fit, refresh = QPushButton('适应窗口'), QPushButton('重新读取')
        self.view = MaskView()
        fit.clicked.connect(self.view.fit)
        refresh.clicked.connect(self.refresh)
        for widget in (self.mode, self.opacity_label, self.opacity, fit, refresh):
            bar.addWidget(widget)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.opacity.valueChanged.connect(self.redraw)
        right.addWidget(self.view, 1)
        self.status = QLabel('选择已在 Labelme 保存的优化 JSON。')
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(82)
        layout.addWidget(self.log)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.save_current = QPushButton('导出当前 PNG…')
        self.save_current.clicked.connect(self.export_current)
        actions.addWidget(self.save_current)
        self.save = QPushButton('导出勾选的 PNG…')
        self.save.clicked.connect(self.export_checked)
        actions.addWidget(self.save)
        self.redraw()
        if initial:
            self.add_paths([initial])

    def update_swatch(self, value):
        css = QColor(*self.colors[value]).name()
        self.swatches[value].setStyleSheet(f'background: {css}; border: 1px solid #7d8891;')

    def apply_color(self, value):
        field = self.inputs[value]
        code = field.text().strip()
        color = QColor(code)
        if len(code) != 7 or not code.startswith('#') or not color.isValid():
            self.log.appendPlainText('请输入 # 加六位十六进制色号，例如 #00FF00。已恢复上次颜色。')
            color = QColor(*self.colors[value])
        self.colors[value] = color.getRgb()[:3]
        field.setText(color.name().upper())
        self.settings.setValue(f'palette/{value}', color.name().upper())
        self.update_swatch(value)
        self.redraw()

    def choose_color(self, value):
        color = QColorDialog.getColor(QColor(*self.colors[value]), self, '设置 ' + NAMES[value])
        if color.isValid():
            self.inputs[value].setText(color.name())
            self.apply_color(value)

    def redraw(self):
        self.view.mode = self.mode.currentData()
        self.view.colors = self.colors
        self.view.opacity = self.opacity.value() / 100
        overlay = self.view.mode == 'overlay'
        self.opacity_label.setText(f'不透明度 {self.opacity.value()}%')
        self.opacity_label.setVisible(overlay)
        self.opacity.setVisible(overlay)
        self.view.viewport().update()

    def choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, '选择优化 JSON', str(self.settings.value('mask_input', '')), 'JSON (*.json)')
        self.add_paths(paths)

    def choose_folder(self):
        directory = QFileDialog.getExistingDirectory(self, '导入优化 JSON 文件夹', str(self.settings.value('mask_input', '')))
        if directory:
            paths = sorted(Path(directory).rglob('*.json'))
            self.add_paths(paths)
            if not paths:
                self.log.appendPlainText('所选文件夹中没有 JSON。')

    def add_paths(self, paths):
        known = {self.files.item(i).data(Qt.UserRole) for i in range(self.files.count())}
        first = self.files.count()
        self.files.blockSignals(True)
        for path in paths:
            path = Path(path).resolve()
            if str(path) in known:
                continue
            known.add(str(path))
            item = QListWidgetItem(path.name)
            item.setData(Qt.UserRole, str(path))
            item.setToolTip(str(path))
            item.setCheckState(Qt.Checked)
            self.files.addItem(item)
        self.files.blockSignals(False)
        if self.files.count() > first:
            self.settings.setValue('mask_input', str(Path(self.files.item(first).data(Qt.UserRole)).parent))
            self.files.setCurrentRow(first)

    def refresh(self, *_):
        item = self.files.currentItem()
        if item is None or self.worker:
            return
        path = Path(item.data(Qt.UserRole))
        self.view.set_data(None)
        self.data = None
        self.status.setText(f'正在读取 {path.name}…')
        self.start(lambda _: preview_data(path, self.image_root), self.loaded)

    def loaded(self, data):
        self.data = data
        self.view.set_data(data)
        annotation = data[0]
        self.status.setText(f'{annotation.path.name}   {annotation.size[0]} × {annotation.size[1]}   滚轮放大可查看原图像素，拖动可平移。')

    def start(self, operation, done):
        self.setEnabled(False)
        self.worker = Worker(operation, self)
        self.worker.done.connect(done)
        self.worker.failed.connect(self.error)
        self.worker.progress.connect(lambda message: self.log.appendPlainText(message))
        self.worker.finished.connect(self.finished_work)
        self.worker.start()

    def error(self, message):
        self.status.setText('处理未完成')
        self.log.appendPlainText(message)

    def finished_work(self):
        self.worker.deleteLater()
        self.worker = None
        self.setEnabled(True)

    def export_current(self):
        item = self.files.currentItem()
        if item:
            self.export_paths([Path(item.data(Qt.UserRole))])

    def export_checked(self):
        paths = [Path(self.files.item(i).data(Qt.UserRole)) for i in range(self.files.count())
                 if self.files.item(i).checkState() == Qt.Checked]
        self.export_paths(paths)

    def export_paths(self, paths):
        if not paths:
            self.log.appendPlainText('请先勾选要导出的优化 JSON。')
            return
        directory = QFileDialog.getExistingDirectory(self, '选择训练 PNG 保存目录', str(
            self.settings.value('training_masks', str(paths[0].parent))))
        if not directory:
            return
        self.settings.setValue('training_masks', directory)
        colors = dict(self.colors) if self.encoding.currentData() == 'P' else None
        cached = self.data[:2] if self.data and self.data[0].path in paths else None
        # Process the reviewed image first, then release it before decoding the next.
        if cached:
            paths.remove(cached[0].path)
            paths.insert(0, cached[0].path)
        if len(paths) > 1 or not cached:
            self.view.set_data(None)
            self.data = None
        self.status.setText('正在写入并逐像素回读 PNG…')
        def work(progress):
            nonlocal cached
            count = 0
            for path in paths:
                try:
                    annotation, mask = cached if cached else load_training_mask(path, self.image_root)
                    try:
                        output = save_training_mask(annotation, mask, directory, colors=colors)
                    finally:
                        del annotation, mask
                    progress(f'{path.name} → {output}')
                    count += 1
                except Exception as exc:
                    progress(f'{path.name} 导出失败：{exc}')
                finally:
                    cached = None
            return f'导出完成，成功 {count}，失败 {len(paths)-count}。'
        self.start(work, lambda message: self.status.setText(message))

    def reject(self):
        if self.worker is None:
            super().reject()

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
        else:
            super().closeEvent(event)
