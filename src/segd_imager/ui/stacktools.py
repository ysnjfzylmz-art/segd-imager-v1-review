"""Metadata-only stack selection and explicit user-supplied geometry controls."""
from threading import Event

from PySide6.QtWidgets import (QCheckBox,QComboBox,QFileDialog,QLabel,QLineEdit,
                               QMessageBox,QPlainTextEdit,QPushButton)

from segd_imager.geometry.csv_geometry import (GeometryFrame,load_geometry_csv,
                                              write_geometry_template)
from segd_imager.io.segd.reader import Record
from segd_imager.stack.preparation import build_stack_preparation


CHECK_LABELS={'selection':'Atış seçimi','source_integrity':'Kaynak bütünlüğü',
    'geometry':'Kaynak–alıcı geometrisi','timing':'Zaman / trigger',
    'amplitude':'Ölçek / birim uyumu','correlation':'Korelasyon',
    'component':'Bileşen / yönelim','statics':'Statik düzeltmeler',
    'velocity':'Hız modeli','masks':'Geçerlilik / edit maskeleri',
    'acquisition_domain':'Kara PP kapsamı','engine':'Stack motoru'}
STATUS_LABELS={'ready':'Hazır','blocked':'Engelli','unknown':'Bilinmiyor',
               'not_applicable':'Uygulanmaz'}


class StackPreparationControls:
    """An explicit plan selection is independent of display and exclusions."""
    def __init__(self,owner,page):
        self.owner=owner
        self.selection={}
        self.geometry=None
        self.busy=False
        self._job_token=None
        self.report_view=QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setPlainText('Atışları hazırlık kümesine ekleyin; sonra Hazırlık denetimi seçin.')
        owner.tabs.addTab(self.report_view,'Stack hazırlık')
        page.addWidget(QLabel('1 · STACK İÇİN ATIŞ KÜMESİ'))
        self.add_current_button=self._button(page,'Geçerli atışı ekle',self.add_current)
        self.add_visible_button=self._button(page,'Listede görünen atışları ekle',self.add_visible)
        self.add_visible_button.setToolTip('Filtre sonrası görünür, güvenle indekslenen kayıt UID’lerini hazırlık kümesine ekler. Görüntüden gizleme veya exclusion değildir.')
        self.remove_current_button=self._button(page,'Geçerli atışı kümeden çıkar',self.remove_current)
        self.clear_selection_button=self._button(page,'Hazırlık kümesini temizle',self.clear_selection)
        self.summary=QLabel()
        page.addWidget(self.summary)
        self.selection_button=self._button(page,'Seçimi / UID listesini incele',self.show_report)
        page.addSeparator()
        page.addWidget(QLabel('2 · KAYNAK–ALICI GEOMETRİSİ'))
        self.template_button=self._button(page,'Geometri CSV şablonu kaydet…',self.choose_template)
        self.template_button.setToolTip('Tam kayıt izleri için UID, iz indeksi ve header kimliklerini yazar. Koordinat ve istasyon alanları boş kalır; veri uydurulmaz.')
        self.frame_kind=QComboBox()
        self.frame_kind.addItem('Koordinat çerçevesi seçin',None)
        self.frame_kind.addItem('Belgeli yerel metrik grid','local_metric')
        self.frame_kind.addItem('Projeksiyonlu metrik CRS','projected_metric')
        self.frame_kind.setAccessibleName('Geometri koordinat çerçevesi türü')
        page.addWidget(self.frame_kind)
        self.frame_id=QLineEdit()
        self.frame_id.setPlaceholderText('CRS veya belgeli yerel grid adı')
        self.frame_id.setAccessibleName('Geometri koordinat çerçevesi kimliği')
        page.addWidget(self.frame_id)
        self.frame_confirm=QCheckBox('XY metre ve doğu/kuzey sırasındadır')
        self.frame_confirm.setToolTip('İçe aktarılan koordinatların açık kullanıcı beyanı. Derece/feet dönüşümü veya EPSG tahmini yapılmaz.')
        page.addWidget(self.frame_confirm)
        self.geometry_import_button=self._button(page,'Geometri CSV içe aktar…',self.choose_geometry)
        self.geometry_clear_button=self._button(page,'Geometri bağlantısını kaldır',self.clear_geometry)
        self.geometry_summary=QLabel('Geometri yüklenmedi. CSV şablonu SPS standardı değildir.')
        page.addWidget(self.geometry_summary)
        page.addSeparator()
        self.readiness_button=self._button(page,'Hazırlık denetimi',self.show_report)
        page.addWidget(QLabel('Bu aşama metadata/geometri hazırlığıdır. NMO, mute ve stack motoru henüz çalışmaz.'))
        self.refresh_summary()

    def _button(self,page,text,callback):
        button=QPushButton(text)
        button.clicked.connect(lambda checked=False:self._ui_action(callback))
        page.addWidget(button)
        return button

    def _ui_action(self,callback):
        try:callback()
        except (ValueError,OSError) as error:
            QMessageBox.warning(self.owner,'Stack hazırlığı',str(error))

    def _invalidate(self):
        self.report_view.setPlainText('Hazırlık girdileri değişti. Güncel UID listesi ve önkoşullar için Hazırlık denetimi seçin.')
        self.refresh_summary()

    def refresh_summary(self):
        count=len(self.selection)
        traces=sum(len(record.traces) for record in self.selection.values())
        self.summary.setText(f'{count} atış · {traces} kayıt izi\nHazırlık kümesi; exclusion veya veri silme değildir.')
        current=self.owner.selected
        self.add_current_button.setEnabled(not self.busy and isinstance(current,Record))
        self.remove_current_button.setEnabled(not self.busy and isinstance(current,Record) and current.uid in self.selection)
        self.add_visible_button.setEnabled(not self.busy and bool(self.owner.entries))
        self.clear_selection_button.setEnabled(not self.busy and bool(count))
        self.template_button.setEnabled(not self.busy and bool(count))
        self.geometry_import_button.setEnabled(not self.busy)
        self.geometry_clear_button.setEnabled(not self.busy and self.geometry is not None)
        for widget in (self.frame_kind,self.frame_id,self.frame_confirm):
            widget.setEnabled(not self.busy and self.geometry is None)
        if self.geometry is not None and not self.busy:
            self.geometry_summary.setText(f'CSV: {len(self.geometry.rows)} satır\nÇerçeve: {self.geometry.frame.frame_id}\nSürüm: {self.geometry.geometry_version[:12]}\nKullanıcı beyanı; saha doğrulaması değildir.')
        elif not self.busy:
            self.geometry_summary.setText('Geometri yüklenmedi. CSV şablonu SPS standardı değildir.')

    def _add(self,records):
        if self.busy:raise ValueError('CSV işlemi bitmeden hazırlık kümesi değiştirilemez.')
        merged=dict(self.selection)
        traces=sum(len(r.traces) for r in merged.values())
        for record in records:
            if not isinstance(record,Record):continue
            previous=merged.get(record.uid)
            next_traces=traces+len(record.traces)-(len(previous.traces) if previous else 0)
            if len(merged)+(previous is None)>1000 or next_traces>100000:
                raise ValueError('İlk pilot sınırı: en fazla 1000 atış ve 100.000 kayıt izi.')
            merged[record.uid]=record
            traces=next_traces
        self.selection=merged
        self._invalidate()

    def add_current(self):
        if not isinstance(self.owner.selected,Record):raise ValueError('Önce güvenle indekslenen bir atış seçin.')
        self._add([self.owner.selected])

    def add_visible(self):
        self._add(record for row,record in enumerate(self.owner.entries)
                   if isinstance(record,Record) and not self.owner.table.isRowHidden(row))

    def on_index_changed(self):
        # A displayed report is an old snapshot after a header/index refresh.
        # Re-evaluation is explicit and uses current source stat/UID membership.
        self._invalidate()

    def remove_current(self):
        if self.busy:raise ValueError('Önce CSV işleminin bitmesini bekleyin.')
        if isinstance(self.owner.selected,Record):self.selection.pop(self.owner.selected.uid,None)
        self._invalidate()

    def clear_selection(self):
        if self.busy:raise ValueError('Önce CSV işleminin bitmesini bekleyin.')
        self.selection={}
        self._invalidate()

    def write_template(self,path):
        if not self.selection:raise ValueError('Şablon için hazırlık kümesine en az bir atış ekleyin.')
        write_geometry_template(path,list(self.selection.values()))

    def import_geometry(self,path,frame):
        # Transactional: a rejected file never replaces a previous valid table.
        table=load_geometry_csv(path,frame)
        self._commit_geometry(table)
        return table

    def _commit_geometry(self,table):
        self.geometry=table
        self._invalidate()

    def clear_geometry(self):
        if self.busy:raise ValueError('Önce CSV işleminin bitmesini bekleyin.')
        self.geometry=None
        self._invalidate()

    def _declared_frame(self):
        if not self.frame_confirm.isChecked():
            raise ValueError('Koordinatların metre ve doğu/kuzey sırasını açıkça belirtin. Derece veya feet içe aktarılmaz.')
        return GeometryFrame(self.frame_id.text().strip(),self.frame_kind.currentData())

    def _submit(self,function,complete,message):
        if self.busy:raise ValueError('Bir CSV işlemi zaten çalışıyor.')
        self.busy=True
        self.geometry_summary.setText(message)
        self.refresh_summary()
        self.owner._token+=1
        token=self._job_token=self.owner._token
        def receive(payload):
            received,result,error=payload
            if self.owner._closing or received!=self._job_token:return
            self.busy=False
            self._job_token=None
            self.refresh_summary()
            if error:QMessageBox.warning(self.owner,'CSV işlemi tamamlanamadı',error)
            else:complete(result)
        self.owner._submit(token,function,receive,Event())

    def choose_template(self):
        if not self.selection:raise ValueError('Önce atışları hazırlık kümesine ekleyin.')
        path,_=QFileDialog.getSaveFileName(self.owner,'Geometri şablonu kaydet','stack_geometry_template.csv','CSV (*.csv)')
        if path:
            records=list(self.selection.values())
            self._submit(lambda:write_geometry_template(path,records),
                lambda result:self.owner.statusBar().showMessage('UID tabanlı şablon kaydedildi; koordinat alanları boştur.'),
                'Geometri şablonu yazılıyor…')

    def choose_geometry(self):
        frame=self._declared_frame()
        path,_=QFileDialog.getOpenFileName(self.owner,'Geometri CSV seçin','','CSV (*.csv)')
        if path:self._submit(lambda:load_geometry_csv(path,frame),self._commit_geometry,'Geometri CSV okunuyor…')

    def report(self):
        return build_stack_preparation(list(self.selection.values()),geometry=self.geometry,
            current_records=[r for r in self.owner.entries if isinstance(r,Record)])

    def show_report(self):
        report=self.report()
        lines=['STACK HAZIRLIĞI — metadata denetimi; kesit üretilmedi',
            f"Seçim: {report['selected_event_count']} atış / {report['selected_trace_count']} iz",
            f"Seçim sürümü: {report['selection_hash']}",'',
            'Hazır: bu kontrol sağlandı · Bilinmiyor: kanıt eksik · Engelli: bilinen engel','']
        for check in report['checks']:
            lines.append(f"{CHECK_LABELS.get(check['id'],check['id'])}: {STATUS_LABELS.get(check['status'],check['status'])}")
            lines.extend('  '+str(reason) for reason in check.get('reasons',[]))
        geometry=report.get('geometry')
        if geometry:
            lines.extend(['',f"Geometri: {geometry['matched_trace_count']} eşleşen / {geometry['missing_trace_count']} eksik / {geometry['conflict_count']} çelişki / {geometry['extra_row_count']} seçime ait olmayan satır"])
            lines.append('Midpoint ve tam yatay offset metadata temelidir; CMP bin, NMO veya fold hesabı değildir.')
            lines.append(f"CSV: {geometry['source_path']} · SHA256: {geometry['source_sha256']}")
            lines.append('İlk 20 eşleşme (metre; tam liste yerel JSON raporunda):')
            for trace in geometry['traces'][:20]:
                lines.append(f"  {trace['record_uid']} / indeks {trace['trace_index']} · "
                    f"midpoint=({trace['midpoint_x_m']:.6g}, {trace['midpoint_y_m']:.6g}) m · "
                    f"tam yatay offset={trace['offset_m']:.6g} m")
        lines.extend(['','Çözümlenmiş event UID listesi (FFID küresel kimlik değildir):'])
        for record in sorted(self.selection.values(),key=lambda r:r.uid):
            lines.append(f'{record.uid} · FFID {record.ffid} · {len(record.traces)} iz · {record.path} @ {record.offset}')
        self.report_view.setPlainText('\n'.join(lines))
        self.owner.tabs.setCurrentWidget(self.report_view)
        if self.owner.details_button.isChecked():
            self.owner.details_window.show_tool()
        else:
            self.owner.details_button.setChecked(True)
        return report
