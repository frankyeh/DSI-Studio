#include <QFileDialog>
#include <QDir>
#include <QUrl>
#include <QMessageBox>
#include <QDragEnterEvent>
#include <QResizeEvent>
#include <QMimeData>
#include <QAction>
#include <QHeaderView>
#include <QStyleFactory>
#include <QNetworkInterface>
#include <QNetworkRequest>
#include <QSysInfo>
#include <QStandardPaths>
#include <QDialog>
#include <QPainter>
#include <QFormLayout>
#include <QLineEdit>
#include <QUuid>
#include <QProcess>
#include <QPointer>
#include <QMenu>
#include <QMenuBar>
#include <QLabel>
#include <QDockWidget>
#include <QAbstractButton>
#include <QAbstractSlider>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QInputDialog>
#include <QEventLoop>
#include <QTimer>
#include <QScreen>
#include <QAbstractScrollArea>

#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QRegularExpression>

#include <algorithm>
#include <cmath>
#include <utility>
#include <functional>
#include <map>
#include <filesystem>
#include <mutex>
#include "mainwindow.h"
#include "ui_mainwindow.h"
#include "ai_agent.hpp"
#include "cmd/ai.hpp"
#include "regtoolbox.h"
#include "reconstruction/reconstruction_window.h"
#include "tracking/tracking_window.h"
#include "opengl/renderingtablewidget.h"
#include "opengl/glwidget.h"
#include "dicom/dicom_parser.h"
#include "view_image.h"
#include "mapping/atlas.hpp"
#include "fib_data.hpp"
#include "connectometry/group_connectometry_analysis.h"
#include "connectometry/createdbdialog.h"
#include "connectometry/db_window.h"
#include "connectometry/group_connectometry.hpp"
#include "libs/dsi/image_model.hpp"
#include "manual_alignment.h"
#include "auto_track.h"
#include "xnat_dialog.h"
#include "console.h"
#include "fiber_data_hub.hpp"


QString access_token;
extern MainWindow* main_window;
void checkForVersionSpecificBugs(const QString& bugListText)
{
    QDate compDate = QDate::fromString(__DATE__, "MMM dd yyyy");
    if (!compDate.isValid())
        return;

    auto match_date = [&](auto op,auto date) -> bool
    {
        QDate rangeDate = QDate::fromString(date, "M/d/yyyy");
        if (!rangeDate.isValid())
            rangeDate = QDate::fromString(date, "MM/dd/yyyy");
        if (!rangeDate.isValid())
            return false;
        if (op == ">=") return (compDate >= rangeDate);
        else if (op == "<=") return (compDate <= rangeDate);
        else if (op == ">") return (compDate > rangeDate);
        else if (op == "<") return (compDate < rangeDate);
        return false;
    };

    QStringList matchingBugs;
    for (auto line : bugListText.split('\n', Qt::SkipEmptyParts))
    {
        if (!line.contains("versions"))
            continue;
        if (line.contains("windows") && !QSysInfo::productType().contains("windows"))
            continue;
        if (line.contains("macos") && !QSysInfo::productType().contains("macos"))
            continue;
        if (line.contains("ubuntu") && !QSysInfo::productType().contains("ubuntu"))
            continue;

        int start = line.indexOf('['), end = line.indexOf(']');
        if (start == -1 || end == -1 || end <= start)
            continue;
        QString spec = line.mid(start + 1, end - start - 1).trimmed();
        QString desc = line.mid(end + 1).trimmed();
        if (!spec.startsWith("versions ") || desc.isEmpty())
            continue;
        QStringList conds = spec.trimmed().split(' ', Qt::SkipEmptyParts);
        bool match = true;
        for(size_t i = 2;i < conds.size(); i += 2)
            if(!match_date(conds[i-1].trimmed(),conds[i].trimmed()))
            {
                match = false;
                break;
            }
        if (match)
            matchingBugs.append(desc);
    }

    if (!matchingBugs.isEmpty())
        QMessageBox::critical(nullptr, "Program Update Recommended",
                              "This DSI Studio version is affected by the following issues:\n\n- " +
                              matchingBugs.join("\n- ") +
                              "\n\nIt is highly recommended to update DSI Studio to the latest version to avoid these issues.");
}



extern std::vector<std::filesystem::path> fib_template_list;
bool match_btable(const std::vector<std::filesystem::path>& targets,const std::vector<std::filesystem::path>& sources,
                  const std::filesystem::path& out_dir,bool overwrite,std::vector<std::string>& notes,std::string& error_msg);
std::vector<tracking_window*> tracking_windows;
// AI tutor: points at a live control the user clicks; never clicks, triggers, or runs a command itself
// gesture -> its stroke in fractions of the control and its label; one point: the cursor glides in and acts there;
// the 3D-view strokes follow GLWidget::mouseMoveEvent
static const std::map<QString,std::pair<QPolygonF,QString>> tutor_gestures{
    {"drag",{{{0.3,0.4},{0.7,0.6}},"drag"}},
    {"rect",{{{0.3,0.4},{0.7,0.6}},"drag"}},
    {"shift",{{{0.3,0.5},{0.4,0.38},{0.5,0.6},{0.6,0.4},{0.7,0.55}},"Shift + drag"}},
    {"freehand",{[]{QPolygonF loop;for(int i = 0;i <= 24;++i) loop << QPointF(0.5+0.2*std::cos(i*0.2618),0.5+0.2*std::sin(i*0.2618)*(1.0+0.15*std::sin(i*0.7854)));return loop;}(),"drag"}},
    {"sphere",{{{0.5,0.5},{0.62,0.58}},"drag from the center"}},
    {"rotate",{[]{QPolygonF arc;for(int i = 0;i <= 16;++i) arc << QPointF(0.3+0.025*i,0.5+0.08*std::sin(i*0.19635));return arc;}(),"left drag: rotate"}},
    {"roll",{[]{QPolygonF arc;for(int i = 0;i <= 8;++i) arc << QPointF(0.5+0.58*std::cos(0.6109+i*0.0436),0.5+0.58*std::sin(0.6109+i*0.0436));return arc;}(),"left drag from a corner: roll"}}, // a press outside the inscribed circle rolls
    {"zoom",{{{0.5,0.62},{0.5,0.38}},"right drag up: zoom in"}},
    {"pan",{{{0.4,0.5},{0.6,0.5}},"middle drag: pan"}},
    {"click",{{{0.5,0.5}},"click"}},
    {"double",{{{0.5,0.5}},"double-click"}},
    {"right",{{{0.5,0.5}},"right-click"}},
    {"wheel",{{{0.5,0.5}},"scroll wheel: zoom"}}};
class control_ring : public QWidget // a click-through accent around one control (or its menu item), following it until cleared or the control is gone
{
    QPointer<QWidget> target;
    QPointer<QAction> item; // a menu-bar title or menu item of target
    QString gesture; // a tutor_gestures key, animated over the control, drawn outside the GL framebuffer; the words go in the ask_user dialog
    int frame = 0;
public:
    std::function<void(void)> on_act; // ask_user_act: the user clicked, chose, or finished a stroke on the target
    QRect screen_rect(void) const
    {
        if(!target)
            return QRect();
        auto area = target->rect();
        if(auto* bar = qobject_cast<QMenuBar*>(target.data());bar && item)
            area = bar->actionGeometry(item);
        if(auto* menu = qobject_cast<QMenu*>(target.data());menu && item)
            area = menu->actionGeometry(item);
        return area.translated(target->mapToGlobal(QPoint(0,0)));
    }
    control_ring(QWidget* target_,const QString& gesture_,QAction* item_ = nullptr) : QWidget(target_->window()),target(target_),item(item_),gesture(gesture_)
    {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setFocusPolicy(Qt::NoFocus);
        for(QWidget* w = target;w;w = w->isWindow() ? nullptr : w->parentWidget())
            w->installEventFilter(this); // moving, scrolling, hiding, or resizing the target or any ancestor moves the ring
        if(auto* view = qobject_cast<QAbstractScrollArea*>(target))
            view->viewport()->installEventFilter(this); // a view's mouse presses arrive at its viewport
        connect(target,&QObject::destroyed,this,&QObject::deleteLater);
        if(auto* combo = qobject_cast<QComboBox*>(target)) // choosing an item, not opening the list
            connect(combo,&QComboBox::activated,this,[this]{if(on_act) on_act();});
        if(!gesture.isEmpty())
            startTimer(40);
        place();
    }
    void timerEvent(QTimerEvent* e) override // the demonstration plays once, about 2 s
    {
        if(++frame >= 50)
            killTimer(e->timerId());
        update();
    }
    void place(void) // covers the target's window, so the ring is clamped inside it
    {
        if(!target || !target->isVisible())
            return hide();
        if(target->window() != parentWidget()) // its dock was floated or docked again
            setParent(target->window());
        setGeometry(parentWidget()->rect());
        show();
        raise();
        update();
    }
    bool eventFilter(QObject* o,QEvent* e) override
    {
        bool on_target = o == target || o->parent() == target; // the target or its viewport
        if(e->type() == QEvent::MouseButtonPress && on_target) // the user takes over: stop the demonstration
            gesture.clear();
        if(e->type() == QEvent::MouseButtonRelease && on_target && on_act && !qobject_cast<QComboBox*>(target.data()))
            on_act();
        if(e->type() == QEvent::Move || e->type() == QEvent::Resize || e->type() == QEvent::Show || e->type() == QEvent::Hide || e->type() == QEvent::MouseButtonPress)
            place();
        return false;
    }
    void paintEvent(QPaintEvent*) override
    {
        if(!target)
            return;
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        auto clip = QRectF(rect()).adjusted(2,2,-2,-2);
        for(QWidget* w = target->isWindow() ? nullptr : target->parentWidget();w && w != parentWidget();w = w->parentWidget())
            clip &= QRectF(w->mapTo(parentWidget(),QPoint(0,0)),w->size()).adjusted(-3,-3,3,3); // a scroll area hides the scrolled-out part
        auto ring = QRectF(screen_rect().translated(-mapToGlobal(QPoint(0,0)))).adjusted(-3,-3,3,3).intersected(clip);
        if(ring.isEmpty())
            return;
        p.setPen(QPen(QColor("#f59e0b"),3));
        p.drawRoundedRect(ring,8,8);
        if(gesture.isEmpty())
            return;
        // a stroke: press (frames 0-5), drag (6-39), release (40-49); a single point: glide in (0-39), then act
        const auto& [points,label] = tutor_gestures.at(gesture);
        bool glide = points.size() == 1;
        QPolygonF stroke;
        for(auto at : points)
            stroke << QPointF(ring.left()+ring.width()*at.x(),ring.top()+ring.height()*at.y());
        if(glide)
            stroke.prepend(stroke[0]+QPointF(60,50));
        auto f = std::clamp((frame-6)/34.0,0.0,1.0)*(stroke.size()-1);
        int k = std::min(int(f),int(stroke.size())-2);
        auto m = stroke[k]+(stroke[k+1]-stroke[k])*(f-k);
        p.setPen(QPen(QColor("#f59e0b"),2,Qt::DashLine));
        p.setBrush(Qt::NoBrush);
        if(gesture == "rect")
            p.drawRect(QRectF(stroke[0],m));
        else if(gesture == "sphere")
            p.drawEllipse(stroke[0],QLineF(stroke[0],m).length(),QLineF(stroke[0],m).length());
        else if(!glide)
            p.drawPolyline(stroke.mid(0,k+1) << m);
        for(int i = 0;frame >= 40 && i < (gesture == "double" ? 2 : gesture == "wheel" ? 0 : glide);++i) // a ripple per click
            p.drawEllipse(m,(frame-40)*2+4+i*8,(frame-40)*2+4+i*8);
        p.setPen(QPen(Qt::black,1));
        p.setBrush(Qt::white);
        p.drawPolygon(QPolygonF({m,m+QPointF(0,18),m+QPointF(5,13),m+QPointF(12,13)}));
        p.setPen(QColor("#f59e0b"));
        p.drawText(m+QPointF(14,26),glide ? (frame >= 40 ? label : QString()) : frame < 6 ? "press" : frame >= 40 ? "release" : label);
    }
};
static QString option_path(const QModelIndex& index) // "Tracking Parameters > Step Size" from the Options tree
{
    auto* item = static_cast<RenderingItem*>(index.internalPointer());
    auto path = item->title.toString();
    while((item = item->parent()) && item->parent())
        path = item->title.toString()+" > "+path;
    return path;
}
static std::vector<std::pair<QWidget*,QAction*>> menu_chain(QAction* a) // the action in its menu, then each menu's own action up to the menu bar
{
    std::vector<std::pair<QWidget*,QAction*>> chain;
    while(a)
    {
        QWidget* owner = nullptr;
        for(auto* each : a->associatedObjects())
            if(each->inherits("QMenu") || each->inherits("QMenuBar"))
                owner = qobject_cast<QWidget*>(each);
        if(!owner)
            break;
        chain.emplace_back(owner,a);
        a = qobject_cast<QMenu*>(owner) ? qobject_cast<QMenu*>(owner)->menuAction() : nullptr;
    }
    return chain;
}
static QString action_path(QAction* a) // "Tracts > Save Tracts As..." from the menus holding the action
{
    QStringList path;
    for(const auto& each : menu_chain(a))
        path.prepend(each.second->text().remove('&'));
    return path.isEmpty() ? a->text().remove('&') : path.join(" > ");
}
static bool in_window(QObject* o,QWidget* window) // excludes the separate windows that MainWindow parents; a floating dock or menu stays with its window
{
    for(;o;o = o->parent())
        if(auto* w = qobject_cast<QWidget*>(o))
        {
            auto* top = w->window();
            while((qobject_cast<QDockWidget*>(top) || qobject_cast<QMenu*>(top)) && top->parentWidget())
                top = top->parentWidget()->window();
            return top == window;
        }
    return false;
}
static QString run_command(QObject* o) // "segment_brain" from a control's "run segment_brain" tip: the command its click or change sends
{
    auto* action = qobject_cast<QAction*>(o); // a generated menu item, such as a U-Net model, sends its data as the parameter
    auto data = action && action->data().typeId() == QMetaType::QString ? action->data().toString() : QString();
    for(const auto& tip : {o->property("toolTip").toString(),o->property("statusTip").toString()})
        if(tip.startsWith("run "))
            return tip.mid(4)+(data.isEmpty() || tip.contains('=') ? QString() : "="+data);
    return {};
}
static const char* tutor_kind(QWidget* w) // the only widgets the tutor lists or highlights
{
    if(w->objectName() == "nav_rail")
        return "pages";
    if(qobject_cast<QAbstractButton*>(w))
        return w->isEnabled() ? "button" : "disabled button";
    if(qobject_cast<QDockWidget*>(w)) // a whole panel, such as the region list
        return "panel";
    if(qobject_cast<QComboBox*>(w) || qobject_cast<QAbstractSlider*>(w)) // only one that sends a command; never its value
        return run_command(w).isEmpty() ? nullptr : w->isEnabled() ? "setting" : "disabled setting";
    return w->inherits("QOpenGLWidget") || w->inherits("QGraphicsView") ? "view" : nullptr;
}
// draws the accent around the one tutor control named id (objectName, or class name such as GLWidget) in window;
// run:<command> finds the control that sends that command, so a skill's command maps to its current button;
// option:<id> reveals that option in the Options tree and accents its editor; a menu action is reported by its menu path as text;
// false with the reason in message otherwise
static bool highlight_control(QWidget* window,const QString& id,const QString& gesture,QPointer<QWidget>& ring,QPointer<QObject>& menu_action,QString& message)
{
    QList<QObject*> hits; // the widgets named id, or else the menu actions
    message = "highlighted: "+id;
    auto command = id.startsWith("run:") ? id.mid(4) : QString();
    auto named = [&](QObject* o) // by objectName (or class name such as GLWidget), or by the command it sends: command alone or command=param
    {
        auto run = run_command(o);
        return command.isEmpty() ? o->objectName() == id || o->metaObject()->className() == id : run == command || run.startsWith(command+"=");
    };
    if(id.startsWith("option:")) // kind-qualified, so a same-named button never hides an option
    {
        for(auto* tree : window->findChildren<RenderingTableWidget*>())
            if(auto index = tree->treemodel->indexFor(id.mid(7));tree->isVisible() && in_window(tree,window) && index.isValid())
            {
                tree->reveal(id.mid(7));
                auto* editor = tree->indexWidget(index.siblingAtColumn(1));
                hits << (editor ? editor : tree);
                message = "option: "+option_path(index);
            }
    }
    else
        for(auto* each : window->findChildren<QWidget*>())
            if(each->isVisible() && in_window(each,window) && tutor_kind(each) && named(each))
                hits << each;
    if(hits.isEmpty())
        for(auto* action : window->findChildren<QAction*>())
            if(in_window(action,window) && action->isVisible() && (named(action) || (action->menu() && named(action->menu())))) // a menu by its own name
                hits << action;
    if(hits.size() != 1 || !hits[0]->property("enabled").toBool()) // QWidget and QAction both have "enabled"
        return message = (hits.isEmpty() ? "control not found or not visible: " : hits.size() > 1 ? "ambiguous control: " : "control is disabled: ")+id,false;
    delete ring; // replaced only after the new request is valid
    menu_action = nullptr;
    if(auto* action = qobject_cast<QAction*>(hits[0]))
    {
        // a ring on the menu-bar title, then on each item down to it, shown when the user opens its menu; nothing opens or triggers
        auto chain = menu_chain(action);
        for(auto each = chain.rbegin();each != chain.rend();++each)
            if(auto* level = new control_ring(each->first,ring ? QString() : gesture,each->second);ring)
                QObject::connect(ring,&QObject::destroyed,level,&QObject::deleteLater);
            else
                ring = level;
        menu_action = action;
        return message = "menu: "+action_path(action),true;
    }
    ring = new control_ring(static_cast<QWidget*>(hits[0]),gesture);
    return true;
}

MainWindow::MainWindow(QWidget *parent) :
        QMainWindow(parent),
        ui(new Ui::MainWindow)
{
    setAcceptDrops(true);
    ui->setupUi(this);
    ui->tabWidget->installEventFilter(this);
    ui->workDir->lineEdit()->installEventFilter(this); // the work directory: typed or pasted, and its list drops on a click

    ui->styles->addItems(QStringList("default") << QStyleFactory::keys());
    ui->styles->setCurrentText(settings.value("styles","Fusion").toString());

    for(auto* table : {ui->recentSrc,ui->recentFib,ui->recentDb,ui->recentImage})
    {
        table->setColumnCount(2);
        table->horizontalHeader()->setSectionResizeMode(0,QHeaderView::ResizeToContents);
        table->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);
        table->setAlternatingRowColors(true);
    }
    QObject::connect(ui->recentFib,SIGNAL(cellDoubleClicked(int,int)),this,SLOT(open_fib_at(int,int)));
    QObject::connect(ui->recentSrc,SIGNAL(cellDoubleClicked(int,int)),this,SLOT(open_src_at(int,int)));
    // a recent database opens to View (double click too) or Analysis
    for(auto [button,command_name] : std::initializer_list<std::pair<QPushButton*,const char*> >{{ui->view_selected_db,"open_db"},{ui->analyze_selected_db,"open_connectometry"}})
        connect(button,&QPushButton::clicked,this,[this,name = command_name]
        {
            if(auto* item = ui->recentDb->item(ui->recentDb->currentRow(),0);item && !command({name,item->data(Qt::UserRole).toString().toStdString()}) && !error_msg.empty())
                QMessageBox::critical(this,"ERROR",QString::fromStdString(error_msg));
        });
    connect(ui->recentDb,&QTableWidget::cellDoubleClicked,ui->view_selected_db,&QPushButton::click);
    connect(ui->open_selected_image,&QPushButton::clicked,this,[this]
    {
        if(auto* item = ui->recentImage->item(ui->recentImage->currentRow(),0);item && !command({"open_image",item->data(Qt::UserRole).toString().toStdString()}) && !error_msg.empty())
            QMessageBox::critical(this,"ERROR",QString::fromStdString(error_msg));
    });
    connect(ui->recentImage,&QTableWidget::cellDoubleClicked,ui->open_selected_image,&QPushButton::click);
    updateRecentList();

    auto workdir_list = settings.value("WORK_PATH").toStringList();
    if (!settings.contains("WORK_PATH"))
        ui->workDir->addItem(QDir::currentPath());

    tipl::qt::working_dirs << QUrl::fromLocalFile(QStandardPaths::writableLocation(QStandardPaths::DesktopLocation));
    tipl::qt::working_dirs << QUrl::fromLocalFile(QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation));
    tipl::qt::working_dirs << QUrl::fromLocalFile(QStandardPaths::writableLocation(QStandardPaths::DownloadLocation));

    for(const auto& each : workdir_list)
        if(QFileInfo::exists(each))
        {
            ui->workDir->addItem(each);
            tipl::qt::working_dirs << QUrl::fromLocalFile(each);
        }
    if(!ui->workDir->count())
        ui->workDir->addItem(QDir::currentPath());
    for(auto& each : fib_template_list)
        if(std::filesystem::exists(each))
            ui->template_list->addItem(each.stem().string().c_str());
    ui->tabWidget->setCurrentIndex(0);
    ui->template_list->setCurrentRow(0);
    for(auto* each : std::initializer_list<QWidget*>{ui->tract_input_batch,ui->tract_reconstruction_batch,ui->tract_tracking_batch,
                                                     ui->tract_dicom_tab,ui->tract_others_tab,ui->recent_src_card,ui->recent_src_actions,
                                                     ui->recent_template_card,ui->recent_template_actions,ui->NII_qc,ui->conn_import_more})
        each->hide(); // until its toggle or segment is checked
    // b-table matching: Add/Remove edit the target and source lists; Run converts each source (match_btable)
    for(auto [add,remove,list] : {std::tuple{ui->match_target_add,ui->match_target_remove,ui->match_target_list},
                                  std::tuple{ui->match_source_add,ui->match_source_remove,ui->match_source_list}})
    {
        connect(add,&QPushButton::clicked,this,[this,list = list] // each item shows the file name and keeps the path
        {
            for(const auto& file : tipl::qt::open_image_files(this,ui->workDir->currentText(),"SRC files (*.sz *src.gz);;All files (*)"))
                (new QListWidgetItem(QFileInfo(file).fileName(),list))->setData(Qt::UserRole,file);
        });
        connect(remove,&QPushButton::clicked,this,[list = list]{qDeleteAll(list->selectedItems());});
    }
    connect(ui->match_output_browse,&QPushButton::clicked,this,[this]
    {
        if(auto dir = QFileDialog::getExistingDirectory(this,"Output folder",ui->workDir->currentText());!dir.isEmpty())
            ui->match_output->setText(dir);
    });
    connect(ui->match_run,&QPushButton::clicked,this,[this]
    {
        auto files = [](QListWidget* list)
        {
            std::vector<std::filesystem::path> result;
            for(int i = 0;i < list->count();++i)
                result.push_back(tipl::qt::to_path(list->item(i)->data(Qt::UserRole).toString()));
            return result;
        };
        std::string error_msg;
        std::vector<std::string> notes;
        bool result = match_btable(files(ui->match_target_list),files(ui->match_source_list),tipl::qt::to_path(ui->match_output->text()),
                                   ui->match_overwrite->isChecked(),notes,error_msg);
        for(size_t i = 0;i < notes.size();++i) // an ignored target is struck out with its reason after the file name
        {
            auto* item = ui->match_target_list->item(int(i));
            auto font = item->font();
            font.setStrikeOut(!notes[i].empty());
            item->setFont(font);
            item->setForeground(notes[i].empty() ? QBrush() : QBrush(Qt::gray));
            item->setText(QFileInfo(item->data(Qt::UserRole).toString()).fileName() + (notes[i].empty() ? QString() : "  ("+QString::fromStdString(notes[i])+")"));
        }
        if(result)
            QMessageBox::information(this,QApplication::applicationName(),"b-table matching completed");
        else
            QMessageBox::critical(this,"ERROR",error_msg.c_str());
    });

    {
        news = settings.value("login_news").toString();
        address = settings.value("login_address",QLocale::countryToString(QLocale::system().country())).toString();
        host_name = settings.value("login_hostname",QHostInfo::localHostName().isEmpty() ? QSysInfo::machineHostName() : QHostInfo::localHostName()).toString();
        username = settings.value("login_id",
                QDir(QStandardPaths::writableLocation(QStandardPaths::HomeLocation)).dirName() + "," +
                QUuid::createUuid().toString(QUuid::WithoutBraces) + "," +
                QLocale::countryToString(QLocale::system().country())).toString();
        if(!settings.contains("login_id"))
            settings.setValue("login_id",username);
        // the registering entity and information, each whole, as label/value rows
        ui->settings_registration->setText("<table><tr><td style='color:#67676c;padding:2px 14px 2px 0px;'>Registering entity</td><td style='padding:2px 0px;'>"+
                                           username.toHtmlEscaped()+"</td></tr><tr><td style='color:#67676c;padding:2px 14px 2px 0px;'>Registering information</td><td style='padding:2px 0px;'>"+
                                           (host_name+", "+address).toHtmlEscaped()+"</td></tr></table>");

        {
            QString license_text;
            {
                QFile file(QApplication::applicationDirPath()+"/LICENSE");
                if(!file.open(QIODevice::ReadOnly))
                    throw std::runtime_error("cannot locate license file");
                license_text = file.readAll();
            }
            auto* dialog = new QDialog(this);
            dialog->setWindowTitle(" "); // a frame to move and resize, without a caption (an empty title would show the application name)
            dialog->setWindowFlags(Qt::Dialog|Qt::WindowTitleHint|Qt::CustomizeWindowHint);
            dialog->setModal(true);
            dialog->setStyleSheet(
                "QDialog{background-color:#ffffff;}"
                "QLabel#login_heading{font-weight:600;color:#202124;}"
                "QLabel#login_note{color:#5f6368;}"
                "QFrame#login_card{background-color:#f7f7f8;border:1px solid #dddddf;border-radius:10px;}"
                "QFrame#login_card QTextBrowser{background:transparent;border:none;}"
                "QLineEdit{border:1px solid #d9d9dc;border-radius:7px;padding:5px 8px;background-color:#f7f7f8;color:#3c4043;}"
                "QPushButton{color:#202124;background-color:#f4f4f5;border:1px solid #d9d9dc;border-radius:7px;padding:7px 18px;}"
                "QPushButton:hover{background-color:#e9e9eb;}"
                "QPushButton#login_accept{color:#ffffff;background-color:#1a73e8;border:none;font-weight:600;}"
                "QPushButton#login_accept:hover{background-color:#1765cc;}");
            auto label = [](const QString& text,const char* name)
            {
                auto* label = new QLabel(text);
                label->setObjectName(name);
                label->setWordWrap(true);
                return label;
            };
            auto* layout = new QVBoxLayout(dialog);
            layout->setContentsMargins(20,18,20,16);
            layout->setSpacing(12);
            // news and license as two cards side by side
            auto* cards = new QHBoxLayout;
            cards->setSpacing(12);
            for(const auto& [heading,text] : std::initializer_list<std::pair<QString,QString> >{{"News and updates",news},{"License",license_text}})
            {
                auto* card = new QFrame;
                card->setObjectName("login_card");
                auto* card_layout = new QVBoxLayout(card);
                card_layout->setContentsMargins(14,12,14,12);
                card_layout->addWidget(label(heading,"login_heading"));
                auto* browser = new QTextBrowser;
                browser->setMarkdown(text);
                browser->setOpenExternalLinks(true);
                card_layout->addWidget(browser);
                cards->addWidget(card,1);
            }
            checkForVersionSpecificBugs(news);
            layout->addLayout(cards,1);
            // one row: the registration and its note on the left, the decision on the right
            auto* entity = new QLineEdit(username);
            entity->setReadOnly(true);
            auto* form = new QFormLayout;
            form->addRow("Registering entity:",entity);
            form->addRow("Registering information:",label(host_name+", "+address,"login_note"));
            form->addRow(label("By clicking Accept & Sign in, you agree to the licensing terms and sign in with this registration.","login_note"));
            auto* accept = new QPushButton("Accept && Sign in");
            accept->setObjectName("login_accept");
            accept->setDefault(true);
            auto* decline = new QPushButton("Decline && Exit");
            connect(accept,&QPushButton::clicked,dialog,&QDialog::close);
            connect(accept,&QPushButton::clicked,this,&MainWindow::login);
            connect(decline,&QPushButton::clicked,dialog,&QDialog::close);
            connect(decline,&QPushButton::clicked,this,&MainWindow::close);
            auto* bottom = new QHBoxLayout;
            bottom->setSpacing(8);
            bottom->addLayout(form,1);
            bottom->addSpacing(12);
            bottom->addWidget(decline,0,Qt::AlignBottom);
            bottom->addWidget(accept,0,Qt::AlignBottom);
            layout->addLayout(bottom);
            dialog->resize(860,560);
            dialog->show();
        }
    }

    // Connect command buttons
    {
        for(auto* button : findChildren<QPushButton*>())
        {
            QString tip = button->statusTip();
            if(!tip.startsWith("run "))
                continue;
            std::string command_name = tip.mid(4).trimmed().toStdString();
            connect(button,&QPushButton::clicked,this,[this,command_name]
            {
                if(!command({command_name}) && !error_msg.empty())
                    QMessageBox::critical(this,"ERROR",QString::fromStdString(error_msg));
            });
        }
    }

    ai_agent = new AIAgent(this);
}

template<typename Fn>
static void post_with_retry(QNetworkAccessManager& manager,QObject* context,QNetworkRequest request,QByteArray payload,Fn on_ok,int retries = 1)
{
    request.setAttribute(QNetworkRequest::Http2AllowedAttribute,false);
    request.setTransferTimeout(15000);
    auto* reply = manager.post(request,payload);
    QObject::connect(reply,&QNetworkReply::finished,context,[&manager,context,request,payload,on_ok,retries,reply]()
    {
        reply->deleteLater();
        if(reply->error() == QNetworkReply::NoError)
            return on_ok(QString::fromUtf8(reply->readAll()));
        qWarning() << "login failed:" << reply->error() << reply->errorString();
        if(retries > 0)
            QTimer::singleShot(2000,context,[&manager,context,request,payload,on_ok,retries]()
            {
                post_with_retry(manager,context,request,payload,on_ok,retries-1);
            });
    });
}

extern const char* version_string;
void MainWindow::login(void)
{
    setWindowTitle(windowTitle() + "(Offline)");
    auto* dns_src = new QDnsLookup(QDnsLookup::TXT,QString("source.")+DSI_STUDIO_LOGIN,this);
    connect(dns_src,&QDnsLookup::finished,this,[this,dns_src]()
    {
        dns_src->deleteLater();
        if(const auto records = dns_src->textRecords();dns_src->error() == QDnsLookup::NoError && !records.isEmpty())
        {
            sources_urls = QString(records.first().values().join("")).split(',',Qt::SkipEmptyParts);
            if(settings.value("hub_sources").toString().isEmpty() && !sources_urls.isEmpty())
            {
                auto reply = get(sources_urls.first());
                connect(reply.get(),&QNetworkReply::finished,this,[this,reply]() mutable
                {
                    if(reply->error() == QNetworkReply::NoError)
                        if(auto data = reply->readAll();!QJsonDocument::fromJson(data).object().value("sources").toArray().isEmpty())
                            settings.setValue("hub_sources",QString::fromUtf8(data));
                    reply.reset();
                });
            }
        }
    });
    dns_src->lookup();

    QDnsLookup *dns = new QDnsLookup(this);
    dns->setType(QDnsLookup::TXT);
    dns->setName(DSI_STUDIO_LOGIN);
    connect(dns,&QDnsLookup::finished,this,[this,dns]()
    {
        dns->deleteLater();
        if(dns->error() != QDnsLookup::NoError)
            return void(qWarning() << "cannot login due to DNS lookup error:" << dns->errorString());
        if(auto records = dns->textRecords();!records.isEmpty())
            info = QString(records.first().values().join("")).split(',');
        if(info.size() >= 1)
        {
            auto reply = get(info[0]);
            connect(reply.get(), &QNetworkReply::finished, this, [=]()
            {
                if (reply->error() == QNetworkReply::NoError)
                {
                    settings.setValue("login_news",QString(reply->readAll()));
                    settings.sync();
                }
            });
        }
        if(info.size() >= 2) // info[1] gives the address and hostname, info[2] is checked only for what info[1] misses
        {
            // the first non-empty value (numbers included, of the given length if any) under a key, compared in lowercase without '_',
            // else under a key plus "name", "code" or "address" (region_name, country_code, zip_code), so "ip" never matches "zip" or "ip_version"
            auto pick = [](const QJsonObject& json,std::initializer_list<const char*> keys,int length = 0)
            {
                for(QString suffix : {"","name","code","address"})
                    for(auto key : keys)
                        for(auto it = json.begin();it != json.end();++it)
                            if(auto value = it.value().toVariant().toString();!value.isEmpty() && (!length || value.size() == length) &&
                               it.key().toLower().remove('_') == key+suffix)
                                return value;
                return QString();
            };
            // saves what is found; true when both the country code and the AS name are found (city may be empty)
            auto save = [this,pick](const QJsonObject& json)
            {
                auto country = pick(json,{"country"},2); // the 2-letter code: "country" may be a full name, then country_code is used
                auto hostname = pick(json,{"as","asname","org","isp"}); // as: "AS701 Verizon Business", as_name before org
                if(!country.isEmpty())
                    settings.setValue("login_address",pick(json,{"city"}) + "," + pick(json,{"region"}) + "," +
                                                      country + " " + pick(json,{"zip","postal"}) + " ");
                if(!hostname.isEmpty())
                    settings.setValue("login_hostname",hostname);
                settings.sync();
                return !country.isEmpty() && !hostname.isEmpty();
            };
            auto reply = get(info[1]);
            connect(reply.get(), &QNetworkReply::finished, this, [=]()
            {
                auto json = reply->error() == QNetworkReply::NoError ? QJsonDocument::fromJson(reply->readAll()).object() : QJsonObject();
                if(save(json) || info.size() < 3)
                    return;
                auto reply2 = get(info[2].arg(pick(json,{"ip","query"})));
                connect(reply2.get(), &QNetworkReply::finished, this, [=]()
                {
                    if (reply2->error() == QNetworkReply::NoError)
                        save(QJsonDocument::fromJson(reply2->readAll()).object());
                });
            });
        }
        if(info.size() >= 5)
        {
            QNetworkRequest request{QUrl(info[3])};
            request.setRawHeader("Content-Type","application/json");
            QJsonObject data{{"name",username},{"fn",host_name},
                             {"os",QSysInfo::productType()+QSysInfo::productVersion()},
                             {"version",QString(version_string)+" "+__DATE__},{"address",address}};
            post_with_retry(manager,this,request,QJsonDocument(data).toJson(),[this](const QString& result)
            {
                if(!result.startsWith('{'))
                    return setWindowTitle(windowTitle().remove("(Offline)") + " " + result);
                auto obj = QJsonDocument::fromJson(result.toUtf8()).object();
                if(obj.contains("title"))
                    setWindowTitle(windowTitle().remove("(Offline)") + " " + obj["title"].toString());
                if(obj.contains("token"))
                {
                    access_token = obj["token"].toString();
                    if(fiber_data_hub) // the hub opened before the token arrived
                        fiber_data_hub->list_restricted_repos();
                }
                if(obj.contains("notice"))
                    QMessageBox::critical(this,"Notice",obj["notice"].toString());
            });
        }
    });
    dns->lookup();
}
void MainWindow::openFile(QStringList file_names)
{
    if(file_names.isEmpty() || file_names[0].isEmpty())
        return;
    QString file_name = file_names[0];
    auto name = file_name.toLower();
    if(!QFileInfo::exists(file_name))
    {
        if(file_name[0] == '-')
            return;
        QMessageBox::critical(this,"ERROR",QString("Cannot find ") +
        file_name + " at current dir: " + QDir::current().dirName());
    }
    else
    {
        if(name.endsWith(".csv"))
        {
            auto lines = tipl::read_text_file(tipl::qt::to_path(file_name));
            if(lines.empty() || !tipl::begins_with(lines[0],"open_fib,"))
            {
                QMessageBox::critical(this,"ERROR","invalid command csv file");
                return;
            }
            if(!loadFib(QString::fromStdString(tipl::split(lines[0],',')[1])))
                return;
            if(!tracking_windows.empty())
            {
                for(size_t i = 1;i < lines.size();++i)
                    if(!tracking_windows.back()->command(tipl::split(lines[i],',')))
                    {
                        if(!tracking_windows.back()->error_msg.empty())
                        QMessageBox::critical(this,"ERROR",tracking_windows.back()->error_msg.c_str());
                        return;
                    }
            }
        }
        else
        if(name.endsWith(".tt.gz") ||
           name.endsWith(".trk") ||
           name.endsWith(".trk.gz") ||
           name.endsWith(".trx"))
        {
            auto file_list = QFileInfo(file_name).dir().entryList(QStringList("*fz"),QDir::Files|QDir::NoSymLinks);
            file_list << QFileInfo(file_name).dir().entryList(QStringList("*fib.gz"),QDir::Files|QDir::NoSymLinks);
            if(file_list.size() == 1)
            {
                if(loadFib(QFileInfo(file_name).absolutePath() + "/" + file_list[0]))
                    for(const auto& each:file_names)
                        tracking_windows.back()->command({"open_tract",each.toStdString()});
            }
            else
                loadFib(file_name);
        }
        else
        if(name.endsWith("fib.gz") ||
           name.endsWith(".fz") ||
           name.endsWith(".dz") ||
           name.endsWith("tck"))
        {
            if(name.endsWith("db.fib.gz") ||
               name.endsWith("db.fz") ||
               name.endsWith(".dz"))
            {
                std::shared_ptr<group_connectometry_analysis> database(new group_connectometry_analysis);
                if(!database->load_database(file_name.toStdString().c_str()))
                {
                    QMessageBox::critical(
                        this,"ERROR",database->error_msg.c_str());
                    return;
                }

                auto* db = new db_window(this,database);
                db->setWindowTitle(file_name);
                db->setAttribute(Qt::WA_DeleteOnClose);
                db->show();

            }
            else
                loadFib(file_name);
        }
        else
        if(name.endsWith("src.gz") || name.endsWith(".sz"))
        {
            loadSrc(file_names);
        }
        else
        if(name.endsWith(".nhdr") ||
           name.endsWith(".nrrd") ||
           name.endsWith(".nii") ||
           name.endsWith(".nii.gz") ||
                name.endsWith(".dcm") ||
                name.endsWith(".nz") ||
                name.endsWith(".mz"))
        {
            loadNii(file_names);
        }
        else {
            QMessageBox::critical(this,"ERROR","Unsupported file extension");
        }
    }
}
void MainWindow::dragEnterEvent(QDragEnterEvent *event)
{
    if(event->mimeData()->hasUrls())
    {
        event->acceptProposedAction();
    }
}

void MainWindow::dropEvent(QDropEvent *event)
{
    event->acceptProposedAction();
    QList<QUrl> droppedUrls = event->mimeData()->urls();
    int droppedUrlCnt = droppedUrls.size();
    QStringList files;
    for(int i = 0; i < droppedUrlCnt; i++)
        files << droppedUrls[i].toLocalFile();
    openFile(files);
}

void MainWindow::open_fib_at(int row,int)
{
    if(auto* item = ui->recentFib->item(row,0))
        loadFib(item->data(Qt::UserRole).toString());
}

void MainWindow::open_src_at(int row,int)
{
    if(auto* item = ui->recentSrc->item(row,0))
        loadSrc({item->data(Qt::UserRole).toString()});
}

void MainWindow::resizeEvent(QResizeEvent* event)
{
    // each page's three stage cards stack, with the arrows between them pointing down, when the window is too narrow
    bool stack = event->size().width() < 1100;
    for(auto* row : {ui->tract_stage_row,ui->conn_stage_row})
        row->setDirection(stack ? QBoxLayout::TopToBottom : QBoxLayout::LeftToRight);
    for(auto* arrow : {ui->tract_arrow_1,ui->tract_arrow_2,ui->conn_arrow_1,ui->conn_arrow_2})
        arrow->setText(QString(QChar(stack ? 0x2193 : 0x2192))); // down or right arrow
    QMainWindow::resizeEvent(event);
}

bool MainWindow::eventFilter(QObject* object,QEvent* event)
{
    // under the tab pages: white, with the DSI Studio logo as a faint centered watermark, as large as the page allows at its aspect ratio
    if(object == ui->tabWidget && event->type() == QEvent::Paint)
    {
        static const QPixmap logo(":/icons/icons/dsi_studio.svg");
        QPainter painter(ui->tabWidget);
        painter.fillRect(ui->tabWidget->rect(),Qt::white);
        QRect area(QPoint(),logo.size().scaled(ui->tabWidget->size(),Qt::KeepAspectRatio));
        area.moveCenter(ui->tabWidget->rect().center());
        painter.setOpacity(0.06);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawPixmap(area,logo);
    }
    // the work directory has no drop-down button: a click into it, when not already editing, drops the list
    if(object == ui->workDir->lineEdit() && event->type() == QEvent::MouseButtonPress && !ui->workDir->lineEdit()->hasFocus())
        ui->workDir->showPopup();
    return QMainWindow::eventFilter(object,event);
}
void MainWindow::closeEvent(QCloseEvent* event)
{
    auto windows = tracking_windows;
    for(auto* window : windows)
        if(window && !window->close())
        {
            event->ignore();
            return;
        }
    ai_agent->close();
    QMainWindow::closeEvent(event);
}


MainWindow::~MainWindow()
{
    if(auto* voice = findChild<QProcess*>("voice_process",Qt::FindDirectChildrenOnly))
    {
        voice->closeWriteChannel();
        if(!voice->waitForFinished(200))
        {
            kill_process_tree(voice);
            voice->waitForFinished(500);
        }
    }
    console.log_window = nullptr;
    QStringList workdir_list;
    for (int index = 0;index < 10 && index < ui->workDir->count();++index)
        workdir_list << ui->workDir->itemText(index);
    auto current = ui->workDir->currentIndex();
    if(current > 0 && current < workdir_list.size())
        workdir_list.move(current,0);
    settings.setValue("WORK_PATH", workdir_list);
    delete ui;

}


void MainWindow::updateRecentList()
{
    auto update = [this](QTableWidget* table,const char* key)
    {
        auto files = settings.value(key).toStringList();
        table->clearContents();
        table->setRowCount(files.size());

        for(int row = 0;row < files.size();++row)
        {
            QFileInfo info(files[row]);
            table->setRowHeight(row,20);
            table->setItem(row,0,new QTableWidgetItem(info.fileName()));
            table->setItem(row,1,new QTableWidgetItem(info.absolutePath()));

            for(int col = 0;col < 2;++col)
            {
                auto* item = table->item(row,col);
                item->setFlags(item->flags() & ~Qt::ItemIsEditable);
                item->setData(Qt::UserRole,files[row]);
                if(!info.exists())
                    item->setForeground(Qt::gray);
            }
        }
        table->setHorizontalHeaderLabels({"File Name","Directory"});
    };

    update(ui->recentFib,"recentFibFileList");
    update(ui->recentSrc,"recentSrcFileList");
    update(ui->recentDb,"recentDbFileList");
    update(ui->recentImage,"recentImageFileList");
}


void MainWindow::addRecent(QString filename,const char* key)
{
    auto files = settings.value(key).toStringList();
    QFileInfo info(filename);
    for(int index = files.size()-1;index >= 0;--index)
        if(QFileInfo(files[index]) == info)
            files.removeAt(index);
    files.prepend(QDir::toNativeSeparators(info.absoluteFilePath()));
    while (files.size() > MaxRecentFiles)
        files.removeLast();
    settings.setValue(key,files);
    updateRecentList();
}
void MainWindow::addFib(QString filename)
{
    addRecent(filename,"recentFibFileList");
}
void MainWindow::addSrc(QString filename)
{
    addRecent(filename,"recentSrcFileList");
}
void shift_track_for_tck(std::vector<std::vector<float> >& loaded_tract_data,tipl::shape<3>& geo);
extern QByteArray default_geo,default_state;
QString command_window_id(QWidget* window)
{
    const char* type =
        qobject_cast<MainWindow*>(window) ? "main" :
        qobject_cast<tracking_window*>(window) ? "tracking" :
        qobject_cast<reconstruction_window*>(window) ? "recon" :
        qobject_cast<group_connectometry*>(window) ? "connectometry" :
        qobject_cast<view_image*>(window) ? "image" : nullptr;
    return type ? command_window_id(window,type) : QString();
}
static QString any_window_id(QWidget* w) // a data window's id, or "window<address>" for another visible window, such as the Fiber Data Hub or a dialog
{
    if(qobject_cast<AIAgent*>(w)) // the agent chat window, so an agent can move it off the window it teaches
        return w->isVisible() ? "agent" : QString();
    auto id = command_window_id(w);
    return !id.isEmpty() || !w->isWindow() || !w->isVisible() || qobject_cast<QDockWidget*>(w) ||
           w->windowType() == Qt::Popup || w->windowType() == Qt::ToolTip ? id : command_window_id(w,"window");
}
QString command_window_type(const QString& id)
{
    if(id == "main")
        return "main";
    if(id.startsWith("tracking"))
        return "tracking";
    if(id.startsWith("recon"))
        return "recon";
    if(id.startsWith("connectometry"))
        return "connectometry";
    if(id.startsWith("image"))
        return "image";
    return QString();
}
void MainWindow::report_and_target_window(QWidget* window)
{
    auto id = command_window_id(window);
    tipl::out() << "window created, id: " << id.toStdString();
    ai_agent->update_current_window(window);
}
bool MainWindow::loadFib(QString filename)
{
    std::shared_ptr<fib_data> new_handle(new fib_data);
    if (!new_handle->load_from_file(tipl::qt::to_path(filename)))
    {
        error_msg = new_handle->error_msg;
        if(!new_handle->error_msg.empty())
            QMessageBox::critical(this,"ERROR",new_handle->error_msg.c_str());
        return false;
    }
    tracking_windows.push_back(new tracking_window(this,new_handle));
    report_and_target_window(tracking_windows.back());
    tracking_windows.back()->setAttribute(Qt::WA_DeleteOnClose);
    tracking_windows.back()->setWindowTitle(filename);
    if(filename.contains("/presentation/"))
    {
        tracking_windows.back()->command({"load_workspace",QFileInfo(filename).absolutePath().toStdString()});
        tracking_windows.back()->command({"presentation_mode"});
    }
    else
    if(!filename.contains(QCoreApplication::applicationDirPath()))
    {
        addFib(filename);
        add_work_dir(QFileInfo(filename).absolutePath());
    }
    tracking_windows.back()->showNormal();
    tracking_windows.back()->resize(1200,700);
    if(tipl::ends_with(filename.toStdString(),{".trk.gz",".trk",".tck",".tt.gz",".trx"}))
    {
        tracking_windows.back()->command({"open_tract",filename.toStdString()});
        if(filename.endsWith(".tck"))
        {
            tipl::shape<3> geo;
            shift_track_for_tck(tracking_windows.back()->tractWidget->tract_models.back()->get_tracts(),geo);
        }
    }
    if(!default_geo.size())
        default_geo = tracking_windows.back()->saveGeometry();
    if(!default_state.size())
        default_state = tracking_windows.back()->saveState();

    QFileInfo info(filename);
    auto base = info.completeBaseName();
    if(int p = base.lastIndexOf('_');!filename.endsWith("_dseg.nii.gz",Qt::CaseInsensitive) && p >= 0)
    {
        auto dseg_file = info.dir().filePath(
            base.left(p)+"_dseg.nii.gz");
        if(QFileInfo::exists(dseg_file))
            tracking_windows.back()->command({"open_region",dseg_file.toUtf8().constData()});
    }
    return true;
}
void MainWindow::loadNii(QStringList file_names)
{
    view_image* dialog = new view_image(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    if(!dialog->open(file_names))
    {
        delete dialog;
        return;
    }
    addRecent(file_names[0],"recentImageFileList");
    report_and_target_window(dialog);
    dialog->show();
}

bool MainWindow::loadSrc(QStringList filenames)
{
    if(filenames.empty())
    {
        error_msg = "cannot find SRC.gz files in the directory. Please create SRC files first.";
        QMessageBox::critical(this,"ERROR",error_msg.c_str());
        return false;
    }
    try
    {
        tipl::progress prog("SRC reconstruction");
        reconstruction_window* new_mdi = new reconstruction_window(filenames,this);
        report_and_target_window(new_mdi);
        new_mdi->setAttribute(Qt::WA_DeleteOnClose);
        new_mdi->show();
        if(filenames.size() == 1)
        {
            addSrc(filenames[0]);
            add_work_dir(QFileInfo(filenames[0]).absolutePath());
        }
    }
    catch(const std::runtime_error& error)
    {
        error_msg = error.what();
        if(!tipl::prog_aborted)
            QMessageBox::critical(this,"ERROR",error_msg.c_str());
        return false;
    }
    return true;
}

void MainWindow::open_DWI(QStringList filenames)
{
    if(filenames.isEmpty() || filenames[0].isEmpty())
        return;
    tipl::progress prog("Open DWI");
    add_work_dir(QFileInfo(filenames[0]).absolutePath());
    if(QFileInfo(filenames[0]).completeBaseName() == "subject")
    {
        tipl::io::bruker_info subject_file;
        if(!subject_file.load_from_file(filenames[0].toStdString().c_str()))
            return;
        QString dir = QFileInfo(filenames[0]).absolutePath();
        filenames.clear();
        for(unsigned int i = 1;i < 100;++i)
        if(QDir(dir + "/" +QString::number(i)).exists())
        {
            bool is_dwi =false;
            {
                tipl::io::bruker_info method_file;
                QString method_name = dir + "/" +QString::number(i)+"/method";
                if(method_file.load_from_file(tipl::qt::to_path(method_name)) &&
                   method_file["PVM_DwEffBval"].length())
                    is_dwi = true;
            }
            {
                tipl::io::bruker_info imnd_file;
                QString imnd_name = dir + "/" +QString::number(i)+"/imnd";
                if(imnd_file.load_from_file(tipl::qt::to_path(imnd_name)) &&
                   imnd_file["IMND_diff_b_value"].length())
                    is_dwi = true;
            }
            if(is_dwi)
                filenames.push_back(dir + "/" +QString::number(i)+"/pdata/1/2dseq");
        }
        if(filenames.size() == 0)
        {
            QMessageBox::critical(this,"ERROR","No diffusion data in this subject");
            return;
        }
        std::string file_name(subject_file["SUBJECT_study_name"]);
        file_name.erase(std::remove(file_name.begin(),file_name.end(),' '),file_name.end());
        dicom_parser* dp = new dicom_parser(filenames,this);
        dp->set_name(dir + "/" + file_name.c_str() + ".sz");
        dp->setAttribute(Qt::WA_DeleteOnClose);
        dp->showNormal();
        return;
    }

    if(filenames[0].endsWith(".dcm"))
    {
        QString sel = QString("*.")+QFileInfo(filenames[0]).suffix();
        QDir directory = QFileInfo(filenames[0]).absoluteDir();
        QStringList file_list = directory.entryList(QStringList(sel),QDir::Files|QDir::NoSymLinks);
        if(file_list.size() > filenames.size())
        {
            QString msg =
              QString("There are %1 %2 files in the directory. Select all?").arg(file_list.size()).arg(QFileInfo(filenames[0]).suffix());
            int result = QMessageBox::information(this,"Input images",msg,
                                     QMessageBox::Yes|QMessageBox::No|QMessageBox::Cancel);
            if(result == QMessageBox::Cancel)
                return;
            if(result == QMessageBox::Yes)
            {
                filenames = file_list;
                for(int index = 0;index < filenames.size();++index)
                    filenames[index] = directory.absolutePath() + "/" + filenames[index];
            }
        }
    }
    dicom_parser* dp = new dicom_parser(filenames,this);
    dp->setAttribute(Qt::WA_DeleteOnClose);
    dp->showNormal();
    if(dp->dwi_files.empty())
        dp->close();
}

std::filesystem::path rename_dicom(const std::filesystem::path& file_name,std::filesystem::path output,std::string& error_msg);

void MainWindow::add_work_dir(QString dir)
{
    if(ui->workDir->findText(dir) != -1)
        ui->workDir->removeItem(ui->workDir->findText(dir));
    ui->workDir->insertItem(0,dir);
    ui->workDir->setCurrentIndex(0);

    if(tipl::qt::working_dirs.indexOf(dir) != -1)
        tipl::qt::working_dirs.remove(tipl::qt::working_dirs.indexOf(dir));
    tipl::qt::working_dirs << dir;

}

QString MainWindow::work_dir() const
{
    return ui->workDir->currentText();
}



std::vector<std::filesystem::path> rename_dicom_at_dir(std::filesystem::path path,
                                                       std::filesystem::path output,std::string& error_msg);

bool parse_dwi(const std::vector<std::filesystem::path>& file_list,
               std::vector<std::shared_ptr<DwiHeader> >& dwi_files,std::string& error_msg);
std::filesystem::path get_dicom_output_name(const std::filesystem::path& file_name,
                                            const std::string& file_extension, bool add_path);
QStringList search_files(QString dir,QString filter);

void MainWindow::on_workDir_currentTextChanged(const QString &arg1)
{
    if(!arg1.isEmpty())
        QDir::setCurrent(arg1);
}

bool load_image_from_files(QStringList filenames,tipl::image<3>& ref,tipl::vector<3>& vs,tipl::matrix<4,4>& trans);

void MainWindow::on_linear_reg_clicked()
{
    QStringList filename1 = tipl::qt::open_image_files(this,ui->workDir->currentText(),
                                            "Images (*.nii *nii.gz *.dcm);;All files (*)" );
    if(filename1.isEmpty())
        return;


    QStringList filename2 = tipl::qt::open_image_files(this,QFileInfo(filename1[0]).absolutePath(),
                                            "Images (*.nii *nii.gz *.dcm);;All files (*)" );
    if(filename2.isEmpty())
        return;


    tipl::image<3> ref1,ref2;
    tipl::vector<3> vs1,vs2;
    tipl::matrix<4,4> t1,t2;
    if(!load_image_from_files(filename1,ref1,vs1,t1) ||
       !load_image_from_files(filename2,ref2,vs2,t2))
        return;
    std::shared_ptr<manual_alignment> manual(new manual_alignment(this,tipl::reg::subject_image_pre(tipl::image<3>(ref1)),tipl::image<3,unsigned char>(),vs1,
                                                                       tipl::reg::template_image_pre(tipl::image<3>(ref2)),tipl::image<3,unsigned char>(),vs2,tipl::reg::affine,tipl::reg::mutual_info));
    manual->from_T = t1;
    manual->to_T = t2;

    if(manual->exec() != QDialog::Accepted)
        return;
}

std::string quality_check_src_files(const std::vector<std::filesystem::path>& file_list,
                                    bool check_btable,bool use_template,unsigned int template_id);
std::string quality_check_fib_files(const std::vector<std::filesystem::path>& file_list);
std::string quality_check_nii_files(const std::vector<std::filesystem::path>& file_list);

std::vector<std::filesystem::path> search_dwi_nii_bids(const std::filesystem::path& dir);
bool nii2src(const std::vector<std::filesystem::path>& dwi_nii_files,
             const std::filesystem::path& output_dir,
             bool is_bids,
             bool overwrite,
             bool topup_eddy,
             std::string& error_msg);
void search_dwi_nii(const std::filesystem::path& dir,std::vector<std::filesystem::path>& dwi_nii_files);

bool dicom2src_and_nii(std::vector<std::filesystem::path> files,bool overwrite,std::string& error_msg)
{
    auto fail = [&](const std::string& msg){error_msg = msg;return tipl::error() << msg,false;};
    if(files.empty())
        return fail("no files provided");
    std::sort(files.begin(),files.end());
    tipl::progress p("processing DICOM at "+files.front().parent_path().u8string());
    std::string manu,make,report,sequence;
    {
        tipl::io::dicom header;
        if(!header.load_from_file(files[0]))
            return fail("cannot read image volume. skip");
        header.get_sequence_id(sequence);
        header.get_text(0x0008,0x0070,manu);
        header.get_text(0x0008,0x1090,make);
        manu.erase(std::remove(manu.begin(),manu.end(),' '),manu.end());
        make.erase(std::remove(make.begin(),make.end(),' '),make.end());
        std::ostringstream info;
        info << manu.c_str() << " " << make.c_str() << " " << sequence
            << ".TE=" << header.get_float(0x0018,0x0081) << ".TR=" << header.get_float(0x0018,0x0080)  << ".";
        report = info.str();
        if(report.size() < 80)
            report.resize(80);
    }


    std::vector<std::shared_ptr<DwiHeader> > dicom_files;
    std::string parse_error;
    auto nii_file_name = get_dicom_output_name(files[0],"_" + sequence + ".nii.gz",true);

    if(!parse_dwi(files,dicom_files,parse_error) || dicom_files.size() == 1)
    {
        if(tipl::prog_aborted)
            return false;
        if(!parse_error.empty())
            return fail(parse_error);

        if(!overwrite && std::filesystem::exists(nii_file_name))
            return tipl::out() << nii_file_name << " exists. skipping",true;

        tipl::out() << "handled as structure images";
        tipl::image<3> source_images;
        tipl::vector<3> vs;

        if(files.size()==1)
        {
            tipl::io::dicom v;
            if(!v.load_from_file(files[0]))
                return fail("cannot parse dicom file");
            v >> std::tie(source_images,vs);
            if(source_images.empty())
                return fail("cannot read "+files[0].u8string()+" as image, skipping");
        }
        else
        {
            tipl::out() << "parsing " << files.size() << " dicom files";
            tipl::io::dicom_volume v;
            if(!v.load_from_files(files))
                return fail(v.error_msg);
            tipl::out() << "dim: " << v.dim << " vs: " << v.vs;
            tipl::out() << "trans: " << tipl::matrix<3,3,float>(v.orientation_matrix);
            tipl::out() << "dim order: " << tipl::vector<3,int>(v.dim_order);
            tipl::out() << "flipping: " << tipl::vector<3,int>(v.flip);
            v >> source_images;
            v.get_voxel_size(vs);
            if(source_images.empty())
                return fail("cannot read as image volume, skipping");
        }

        tipl::matrix<4,4,float> trans;
        tipl::io::initial_nifti_srow(trans,source_images.shape(),vs);
        return tipl::io::gz_nifti(nii_file_name,std::ios::out) << vs << trans << source_images;
    }

    if(!DwiHeader::has_b_table(dicom_files))
    {
        if(!overwrite && std::filesystem::exists(nii_file_name))
            return tipl::out() << nii_file_name << " exists. skipping",true;
        tipl::out() << "The images do not have b-table. Save as 4D NIFTI" << std::endl;
        auto dicom = dicom_files[0];
        tipl::matrix<4,4> trans;
        tipl::io::initial_nifti_srow(trans,dicom->image.shape(),dicom->voxel_size);

        tipl::image<4> buffer(dicom->image.shape().expand(dicom_files.size()));
        for(unsigned int index = 0;index < dicom_files.size();++index)
        {
            std::copy(dicom_files[index]->image.begin(),
                      dicom_files[index]->image.end(),
                      buffer.begin() + long(index*dicom_files[index]->image.size()));
        }
        tipl::out() << "output 4D NII file";
        return tipl::io::gz_nifti(nii_file_name,std::ios::out) << dicom->voxel_size << trans << report << buffer;
    }

    auto src_name = get_dicom_output_name(files[0],(std::string("_")+sequence+".sz"),true);
    if(!overwrite && std::filesystem::exists(src_name))
        return tipl::out() << src_name << " exists. skipping",true;
    src_data src;
    if(!src.load_from_file(dicom_files,false) ||
       !src.save_to_file(src_name))
        return fail(src.error_msg);
    return true;
}

bool dicom2src_and_nii(const std::filesystem::path& dir,bool overwrite,std::string& error_msg)
{
    tipl::progress prog("convert DICOM to SRC or nifti files");
    std::vector<std::filesystem::path> pending{dir};
    size_t attempted = 0,succeeded = 0;
    for(size_t p = 0,done = 0,total = 0;p < pending.size();++p)
    {
        auto dir_list = tipl::search_dirs(pending[p],std::string());
        total += dir_list.size();
        bool has_dicom = false;
        for(size_t i = 0;i < dir_list.size();++i,++done)
        {
            if(!prog(done,total))
                return false;
            auto dicom_file_list = tipl::search_files(dir_list[i],"*.dcm");
            if(dicom_file_list.empty())
                continue;
            has_dicom = true;
            while(i+1 < dir_list.size() && std::filesystem::exists(dir_list[i+1]/dicom_file_list.front().filename()))
                tipl::search_files(dir_list[++i],"*.dcm",dicom_file_list),++done;
            ++attempted;
            std::string series_error;
            if(dicom2src_and_nii(dicom_file_list,overwrite,series_error))
                ++succeeded;
            else if(!series_error.empty())
                error_msg += (error_msg.empty() ? std::string() : "\n")+series_error;
        }
        if(!has_dicom)
            pending.insert(pending.end(),dir_list.begin(),dir_list.end());
    }
    if(attempted == 0)
        error_msg = "no DICOM files found in "+dir.u8string();
    return attempted != 0 && succeeded != 0;
}




void MainWindow::on_styles_activated(int)
{
    if(ui->styles->currentText() != settings.value("styles","Fusion").toString())
    {
        settings.setValue("styles",ui->styles->currentText());
        QMessageBox::information(this,QApplication::applicationName(),"You will need to restart DSI Studio to see the change");
    }
}

void MainWindow::on_recentFib_cellClicked(int row, int column)
{
    ui->open_selected_fib->setEnabled(true);
}

void MainWindow::on_recentSrc_cellClicked(int row, int column)
{
    ui->open_selected_src->setEnabled(true);
}

void MainWindow::on_open_selected_src_clicked()
{
    if(ui->recentSrc->currentRow() >= 0)
        open_src_at(ui->recentSrc->currentRow(),0);
}

void MainWindow::on_open_selected_fib_clicked()
{
    if(ui->recentFib->currentRow() >= 0)
        open_fib_at(ui->recentFib->currentRow(),0);
}


void MainWindow::on_template_list_itemDoubleClicked(QListWidgetItem *item)
{
    open_template(item->text());
}

bool MainWindow::open_template(QString name)
{
    for(auto& each : fib_template_list)
        if(std::filesystem::path(each).stem().u8string() == name.toStdString())
        {
            if(!loadFib(each.u8string().c_str()))
                return false;
            tracking_windows.back()->work_path.clear();
            return true;
        }
    return error_msg = name.toStdString() + " not a valid template",false;
}


QSharedPointer<QNetworkReply> MainWindow::get(QUrl url)
{
    QNetworkRequest request(url);
    request.setAttribute(QNetworkRequest::Http2AllowedAttribute,false);
    if(url.scheme() == "https" && url.host() == "api.github.com")
    {
        const QString path = url.path();
        request.setRawHeader("Accept",path.contains("/releases/assets/") ? "application/octet-stream" : "application/json");
        if(!access_token.isEmpty() && path.contains("/data-restricted/"))
            request.setRawHeader("Authorization",("token "+access_token).toUtf8());
    }
    return QSharedPointer<QNetworkReply>(manager.get(request),[](QNetworkReply* reply)
    {
        if(reply->isRunning())
            reply->abort();
        reply->deleteLater();
    });
}


static bool command_window(QWidget* target,const std::vector<std::string>& cmd,command_source source,QString& error)
{
    auto run = [&](auto* window)
    {
        if(window->command(cmd,source))
            return true;
        error = QString::fromUtf8(window->error_msg);
        if(error.isEmpty())
            error = "command failed";
        return false;
    };
    if(auto* w = qobject_cast<tracking_window*>(target))
        return run(w);
    if(auto* w = qobject_cast<reconstruction_window*>(target))
        return run(w);
    if(auto* w = qobject_cast<view_image*>(target))
        return run(w);
    if(auto* w = qobject_cast<group_connectometry*>(target))
        return run(w);
    return false;
}

QJsonObject MainWindow::dispatch_cmd(ai_info& info,const QJsonObject& request)
{
    auto fail = [](const QString& error)
    {
        return QJsonObject{{"status","error"},{"result",QJsonArray{
            QJsonObject{{"status","error"},{"error",error}}}}};
    };
    auto strip_ansi = [](QString text)
    {
        static const QRegularExpression ansi_escape(
            QStringLiteral("\x1B\\[[0-?]*[ -/]*[@-~]"));
        return text.remove(ansi_escape);
    };
    bool has_chat = !request["chat"].toString().trimmed().isEmpty() ||
                    !request["reasoning"].toString().trimmed().isEmpty();
    auto no_command_or_fail = [&]{return has_chat ? QJsonObject{{"status","success"},{"result",QJsonArray()}} : fail("missing command field");};
    auto command_json = request["command"];
    if(command_json.isUndefined() || command_json.isNull())
        return no_command_or_fail();

    std::vector<std::vector<std::string>> cmds;
    if(!ai_commands(command_json,cmds))
        return fail("invalid cmd text");
    if(cmds.empty())
        return no_command_or_fail();
    // each hub_open creates a full data window: a batch of them is a cohort download that belongs to hub_download
    if(std::count_if(cmds.begin(),cmds.end(),[](const auto& cmd){return cmd[0] == "hub_open";}) > 1)
        return fail("multiple hub_open commands are not allowed in one request; use hub_download for bulk files");

    QJsonArray results;

    auto find_window = [&](const QString& id) -> QWidget*
    {
        if(id == "main")
            return this;
        for(auto* each : QApplication::allWidgets())
            if(any_window_id(each) == id)
                return each;
        return nullptr;
    };

    for(const auto& cmd : cmds)
    {
        auto command_name = QString::fromUtf8(cmd[0]);
        QString output,error;
        QJsonObject attachment; // web_upload, web_download_prepare, web_download
        QString* prev_capture;
        {
            std::lock_guard<std::mutex> lock(console.edit_buf);
            prev_capture = console.capture;
            console.capture = &output;
        }
        auto prev_cwd = QDir::currentPath();
        auto session_cwd = info.model_settings["cwd"].toString();
        auto base_cwd = session_cwd.isEmpty() ? prev_cwd : session_cwd;
        if(base_cwd != prev_cwd)
            QDir::setCurrent(base_cwd);
        auto finish = [&]
        {
            {
                std::lock_guard<std::mutex> lock(console.edit_buf);
                console.capture = prev_capture;
            }
            if(auto cwd = QDir::currentPath();cwd != base_cwd) // set_work_dir: the chat's directory and the current directory both move
            {
                info.model_settings["cwd"] = cwd;
                info.save_config();
            }
            else
                QDir::setCurrent(prev_cwd);

            QString title;
            if(command_window_type(info.current_window) != "main")
                if(auto* target = find_window(info.current_window))
                    title = QFileInfo(target->windowTitle()).fileName();
            QJsonObject entry{{"type","request"},{"text",command_name},{"window",command_window_type(info.current_window)}};
            if(!title.isEmpty())
                entry["title"] = title;
            if(!error.isEmpty())
                entry["error"] = error;
            info.record_history(entry);

            QJsonObject result{{"cmd",command_name},{"status",error.isEmpty() ? "success" : "error"}};
            if(!output.isEmpty())
                result["output"] = output;
            if(!attachment.isEmpty())
                result["attachment"] = attachment;
            if(!error.isEmpty())
                result["error"] = error+". Read DSI Studio Manuals and retry.";
            results.append(result);
            return error.isEmpty();
        };
        bool tutor = QStringList({"list_ui","highlight_ui","clear_highlight","cancel_ask_user","ask_user","ask_user_modal","ask_user_act"}).contains(command_name); // presentation only: not a recorded command
        tipl::progress prog(tutor ? cmd[0] : command_record(info.current_window,cmd,command_source::AI));

        try
        {
            if(QStringList({"bring_to_front","close","minimize","maximize","move_window"}).contains(command_name))
            {
                auto* target = find_window(info.current_window);
                if(!target)
                    error = "target window not found, terminated by user? Use set_window to select a window first.";
                else if(command_name == "close" && (target == this || target == ai_agent))
                    error = "the main and agent windows cannot be closed by AI";
                else if(command_name == "bring_to_front")
                {
                    target->showNormal();
                    target->raise();
                    target->activateWindow();
                }
                else if(command_name == "minimize")
                    target->showMinimized();
                else if(command_name == "maximize")
                    target->showMaximized();
                else if(command_name == "move_window") // x y [width height] in screen pixels, as list_window reports geometry
                {
                    QList<int> values;
                    bool ok = cmd.size() == 3 || cmd.size() == 5;
                    for(size_t i = 1;ok && i < cmd.size();++i)
                        values << QString::fromStdString(cmd[i]).toInt(&ok);
                    if(!ok)
                        error = "usage: move_window <x> <y> [width] [height]";
                    else
                    {
                        target->showNormal();
                        target->move(values[0],values[1]);
                        if(values.size() == 4)
                            target->resize(values[2],values[3]);
                    }
                }
                else
                    target->close();
            }
            else if(command_name == "set_title")
            {
                if(cmd.size() != 2 || cmd[1].empty())
                    error = "usage: set_title <title>";
                else if(!info.save_title(QString::fromStdString(cmd[1]).simplified()))
                    error = "cannot save title";
                else
                    ai_agent->web_title(info,info.project_titles);
            }
            else if(command_name == "web_upload" || command_name == "web_download_prepare" || command_name == "web_download")
                attachment = ai_agent->web_file(info,cmd,error);
            else if(command_name == "log")
            {
                std::lock_guard<std::mutex> lock(console.edit_buf);
                if(info.log_position == quint64(-1))
                    info.log_position = console.total_size;
                auto end = console.total_size;
                auto first = end-quint64(console.history.size());
                bool full = (cmd.size() > 1 && !cmd[1].empty()) || (cmd.size() > 2 && !cmd[2].empty());
                auto begin = full ? first : std::max(info.log_position,first);
                bool capped = end-begin > 16*1024;
                if(capped)
                    begin = end-16*1024;
                auto text = console.history.mid(qsizetype(begin-first));
                if(capped)
                    text.remove(0,text.indexOf('\n')+1);
                text = strip_ansi(text);
                QStringList lines;
                for(const auto& line : text.split('\n'))
                    if(!line.contains("[DEBUG]"))
                        lines << line;
                output = lines.join('\n').right(4*1024);
                info.log_position = end;
            }
            else if(command_name == "set_window")
            {
                auto param = cmd.size() > 1 ? QString::fromStdString(cmd[1]) : QString();
                if(param.isEmpty() || find_window(param))
                {
                    info.current_window = param.isEmpty() ? "main" : param;
                    output = "current window: "+info.current_window;
                }
                else // fail closed: the rest of the batch must not run on the previous window
                    error = "window \""+param+"\" not found, terminated by user? current window remains: "+info.current_window;
            }
            else if(command_name == "list_window")
            {
                auto* modal = QApplication::activeModalWidget();
                bool application_busy = tipl::status_list.size() > 1;
                QJsonObject windows;
                for(auto* each : QApplication::allWidgets())
                {
                    auto id = any_window_id(each);
                    if(id.isEmpty())
                        continue;
                    bool busy = false;
                    if(auto* tracking = qobject_cast<tracking_window*>(each))
                        busy |= tracking->history.running_commands ||
                                (tracking->tractWidget &&
                                 std::any_of(
                                     tracking->tractWidget->thread_data.begin(),
                                     tracking->tractWidget->thread_data.end(),
                                     [](const auto& thread){return bool(thread);})) ||
                                std::any_of(
                                    tracking->slices.begin(),tracking->slices.end(),
                                    [](const auto& slice)
                                    {
                                        auto custom = std::dynamic_pointer_cast<CustomSliceModel>(slice);
                                        return custom && custom->running;
                                    });
                    else if(auto* gc = qobject_cast<group_connectometry*>(each))
                        busy |= bool(gc->timer);
                    bool waiting = modal && (modal == each || each->isAncestorOf(modal));
                    auto g = each->frameGeometry();
                    windows[id] = QJsonObject{
                        {"status",waiting ? "waiting" : busy ? "busy" : "idle"},
                        {"title",QDir::fromNativeSeparators(each->windowTitle())},
                        {"geometry",QJsonArray{g.x(),g.y(),g.width(),g.height()}} // for move_window
                    };
                    application_busy |= busy;
                }
                for(auto it = shell_tasks.constBegin();it != shell_tasks.constEnd();++it)
                    windows[it.key()] = QJsonObject{{"status","busy"},{"title",it.value()}};
                application_busy |= !shell_tasks.isEmpty();
                QJsonArray progress,screens; // screens: available desktop areas, for arranging windows with move_window
                for(auto* each : QGuiApplication::screens())
                {
                    auto g = each->availableGeometry();
                    screens.append(QJsonArray{g.x(),g.y(),g.width(),g.height()});
                }
                for(size_t i = 1;i < tipl::status_list.size();++i)
                {
                    const auto& s = tipl::status_list[i];
                    progress.append(QJsonObject{
                        {"status",QString::fromStdString(s.status)},
                        {"now",int(s.now)},
                        {"total",int(s.total)},
                        {"at",QString::fromStdString(s.at)}});
                }
                output = QString::fromUtf8(QJsonDocument(QJsonObject{
                    {"application",QJsonObject{{"status",modal ? "waiting" : application_busy ? "busy" : "idle"}}},
                    {"current_window",info.current_window},
                    {"progress",progress},
                    {"screens",screens},
                    {"windows",windows}}).toJson(QJsonDocument::Compact));
            }
            else if(command_name == "cancel_ask_user")
                output = "nothing to cancel"; // an active question is handled at the request boundary while busy
            else if(command_name == "clear_highlight")
            {
                output = tutor_ring || tutor_action ? "cleared" : "nothing to clear";
                delete tutor_ring;
                tutor_action = nullptr;
            }
            else if(tutor) // the tutor's view of the current window: never triggers anything
            {
                auto* target = find_window(info.current_window);
                auto param = cmd.size() > 1 ? QString::fromStdString(cmd[1]) : QString();
                if(!target)
                    error = "target window not found, terminated by user? Use set_window to select a window first.";
                else if(QApplication::activeModalWidget())
                    error = "a dialog is open; ask the user to close it first";
                else if(command_name.startsWith("ask_user") && param.isEmpty())
                    error = "usage: "+command_name+(command_name == "ask_user_act" ? " <instruction>" : " <question> [option]...");
                else if(command_name == "ask_user_act" && !tutor_ring && !tutor_action)
                    error = "highlight a control first";
                else if(command_name.startsWith("ask_user") && tipl::status_list.size() > 2) // a progress besides the startup one and this command's own: waiting would stall it
                    error = "a progress is running; ask after it finishes";
                else if(command_name.startsWith("ask_user")) // the local user's answer is the output; the request waits for it
                {
                    bool act = command_name == "ask_user_act"; // only Cancel: acting on the highlighted control answers "done"
                    auto* ring = static_cast<control_ring*>(tutor_ring.data()); // may be gone after waiting: check tutor_ring then
                    QStringList options;
                    for(size_t i = 2;i < cmd.size();++i)
                        options << QString::fromStdString(cmd[i]);
                    if(act)
                        options = QStringList({"Cancel"});
                    bool answered = false;
                    auto wait = [&](QDialog& dialog) // always on top; ask_user is modeless, so the user follows the instruction in DSI Studio, then answers
                    {
                        QEventLoop loop;
                        QObject::connect(&dialog,&QDialog::finished,&loop,[&]{tutor_question = nullptr;loop.quit();});
                        dialog.setWindowModality(command_name == "ask_user_modal" ? Qt::ApplicationModal : Qt::NonModal);
                        dialog.setWindowFlag(Qt::WindowStaysOnTopHint);
                        dialog.setStyleSheet( // the control ring's amber accent
                            "QDialog{background:#fffbeb;border:3px solid #f59e0b;border-radius:8px}"
                            "QLabel{color:#1f2937;font-size:11pt}"
                            "QPushButton{background:#f59e0b;color:white;font-weight:bold;border:none;border-radius:6px;padding:6px 16px;min-width:60px}"
                            "QPushButton:hover{background:#d97706}"
                            "QLineEdit,QComboBox{border:1px solid #f59e0b;border-radius:6px;padding:4px;background:white}");
                        dialog.setAttribute(Qt::WA_ShowWithoutActivating,command_name != "ask_user_modal"); // keeps an open menu from closing
                        QRect spot = ring ? ring->screen_rect() : QRect(); // the highlight
                        if(auto chain = menu_chain(qobject_cast<QAction*>(tutor_action));ring && !chain.empty() && chain.back().second->menu()) // and the menu that drops from its menu-bar title
                            spot |= QRect(spot.bottomLeft(),chain.back().second->menu()->sizeHint());
                        tutor_question = &dialog;
                        dialog.show();
                        auto* screen = QGuiApplication::screenAt(spot.center());
                        auto area = (spot.isEmpty() || !screen ? dialog.screen() : screen)->availableGeometry();
                        auto size = dialog.frameGeometry().size();
                        QPoint at(area.center().x()-size.width()/2,area.center().y()-size.height()/2); // the screen center, or beside the highlight where it fits
                        if(!spot.isEmpty())
                            at = QPoint(spot.right()+12+size.width() <= area.right() ? spot.right()+12 : spot.left()-12-size.width(),spot.top());
                        dialog.move(std::clamp(at.x(),area.left(),area.right()-size.width()),std::clamp(at.y(),area.top(),area.bottom()-size.height()));
                        loop.exec();
                        if(dialog.result() == -1) // cancel_ask_user
                        {
                            answered = true;
                            output = "Cancel";
                        }
                    };
                    if(options.isEmpty() || options.size() > 4) // none: a typed answer; many: a list
                    {
                        QInputDialog dialog(this); // parented to MainWindow, so closing the selected window cannot delete it while waiting
                        dialog.setWindowTitle("DSI Studio AI");
                        dialog.setLabelText(param);
                        if(!options.isEmpty())
                            dialog.setComboBoxItems(options);
                        wait(dialog);
                        if(!answered && (answered = dialog.result() == QDialog::Accepted))
                            output = dialog.textValue();
                    }
                    else // a few: one button each, such as Done and Cancel
                    {
                        QMessageBox dialog(QMessageBox::NoIcon,"DSI Studio AI",param,QMessageBox::NoButton,this);
                        for(const auto& each : options)
                            dialog.addButton(each,QMessageBox::AcceptRole);
                        dialog.findChild<QDialogButtonBox*>()->setOrientation(Qt::Vertical); // one row each, so a long option shows in full
                        auto done = [&]{answered = true;output = "done";dialog.done(0);};
                        if(act && tutor_action) // dropped with the dialog; a click on its menu-bar title only opens the menu
                            connect(qobject_cast<QAction*>(tutor_action),&QAction::triggered,&dialog,done);
                        else if(act && ring)
                            ring->on_act = done;
                        wait(dialog);
                        if(tutor_ring)
                            static_cast<control_ring*>(tutor_ring.data())->on_act = nullptr;
                        if(!answered && (answered = dialog.clickedButton()))
                            output = dialog.clickedButton()->text();
                    }
                    if(!answered)
                        error = "the user closed the question without answering";
                }
                else if(command_name == "highlight_ui")
                {
                    auto gesture = cmd.size() > 2 ? QString::fromStdString(cmd[2]) : QString();
                    if(param.isEmpty() || cmd.size() > 3 || (!gesture.isEmpty() && !tutor_gestures.count(gesture)))
                        error = "usage: highlight_ui <id> ["+[]{QStringList names;for(const auto& each : tutor_gestures) names << each.first;return names.join('|');}()+"]";
                    else if(!highlight_control(target,param,gesture,tutor_ring,tutor_action,output))
                        error = std::exchange(output,QString());
                }
                else
                {
                    // buttons, views, options and menu actions by id and static label; no field values, tables or file names
                    QJsonArray controls;
                    int total = 0;
                    auto add = [&](const QString& id,const char* kind,QString label,const QString& run = QString())
                    {
                        static const QRegularExpression file_like("\\w\\.\\w|[/\\\\]"); // a label showing a file name or path, such as a loaded slice
                        if(label.contains(file_like))
                            label.clear();
                        if(id.isEmpty() || !(id+" "+label+" "+run).contains(param,Qt::CaseInsensitive) || ++total > 50)
                            return;
                        QJsonObject control{{"id",id},{"kind",kind},{"label",label}};
                        if(!run.isEmpty())
                            control["run"] = run; // the command it sends: highlight_ui run:<command> finds it again
                        controls.append(control);
                    };
                    auto id_of = [](QObject* o,const QString& run) // an unnamed toolbar button or generated menu item is found by its command
                    {
                        auto* menu = qobject_cast<QAction*>(o) ? static_cast<QAction*>(o)->menu() : nullptr; // a menu's own action goes by the menu's name
                        return !o->objectName().isEmpty() ? o->objectName() : menu && !menu->objectName().isEmpty() ? menu->objectName() : run.isEmpty() ? QString() : "run:"+run;
                    };
                    for(auto* each : target->findChildren<QWidget*>())
                        if(!each->isVisible() || !in_window(each,target))
                            continue;
                        else if(auto* kind = tutor_kind(each))
                        {
                            auto* button = qobject_cast<QAbstractButton*>(each);
                            auto run = run_command(each);
                            add(id_of(each,run).isEmpty() && !button ? QString(each->metaObject()->className()) : id_of(each,run),kind,
                                button ? button->text().remove('&') : qobject_cast<QDockWidget*>(each) ? each->windowTitle() : QString(),run);
                        }
                        else if(auto* tree = qobject_cast<RenderingTableWidget*>(each)) // the Options tree, by option id in a stable order
                        {
                            auto ids = tree->treemodel->getParamList();
                            ids.sort();
                            for(const auto& id : ids)
                                add("option:"+id,"option",option_path(tree->treemodel->indexFor(id)));
                        }
                    for(auto* each : target->findChildren<QAction*>())
                        if(auto chain = menu_chain(each);each->isVisible() && in_window(each,target) && !chain.empty() && qobject_cast<QMenuBar*>(chain.back().first)) // reached from the menu bar
                            add(id_of(each,run_command(each)),each->isEnabled() ? "menu" : "disabled menu",action_path(each),run_command(each));
                    output = QString::fromUtf8(QJsonDocument(QJsonObject{{"total",total},{"controls",controls}}).toJson(QJsonDocument::Compact));
                }
            }
            else if(ai_system_command(cmd,info,[this](const QStringList& providers){return ai_agent->agent_settings(providers);},
                                      [this](ai_info& target,const QString& text){return ai_agent->start_ai(target,text,target.model_settings.value("cwd").toString(work_dir()),false);},
                                      output,error)) {}
            else if(command(cmd,command_source::AI)) {}
            else if(error_msg == "unknown command: "+cmd[0])
            {
                auto* target = find_window(info.current_window);
                if(!target) // an error, so the batch stops
                    error = "target window not found, terminated by user? Use set_window to select a window first.";
                else if(!command_window(target,cmd,command_source::AI,error) && error.isEmpty())
                    error = QString::fromStdString(error_msg);
            }
            else
                error = QString::fromStdString(error_msg);
        }
        catch(const std::exception& e){error = e.what();}
        catch(...){error = "unknown error";}

        output = strip_ansi(output);
        error = strip_ansi(error);

        if(!finish())
            break;
    }
    return QJsonObject{
        {"status",results.last().toObject()["status"]},{"result",results}};
}

int run_action_with_wildcard(tipl::program_option<tipl::out>&);
bool MainWindow::command(const std::vector<std::string>& cmd)
{
    return command(cmd,command_source::User);
}
bool MainWindow::command(const std::vector<std::string>& cmd,
                         command_source source)
{
    error_msg.clear();
    auto fail = [&](const std::string& msg){error_msg = msg;return false;};
    auto finish = [&](const std::string& err)
    {
        if(!err.empty())
            return fail(err);
        if(source == command_source::User)
            QMessageBox::information(this,QApplication::applicationName(),"Finished.");
        return true;
    };
    if(cmd.empty())
        return fail("empty command");
    if(source == command_source::User)
        tipl::out() << command_record("main",cmd,source); // the agent's log shows what the user clicked

    if(cmd[0] == "open_hub" || tipl::begins_with(cmd[0],"hub_"))
    {
        if(cmd[0] == "open_hub" && cmd.size() != 1)
            return fail("open_hub takes no arguments");
        if(!fiber_data_hub)
            fiber_data_hub = new FiberDataHub(this);
        fiber_data_hub->showNormal();
        fiber_data_hub->raise();
        fiber_data_hub->activateWindow();
        if(cmd[0] == "open_hub")
            return true;
        if(!fiber_data_hub->command(cmd))
            return fail(fiber_data_hub->error_msg);
        return true;
    }
    if(tipl::begins_with(cmd[0],"xnat_"))
    {
        xnat_facade xnat;
        return xnat.command(cmd) || fail(xnat.error_msg);
    }


    auto get_files = [&](size_t begin = 1)
    {
        QStringList files;
        for(size_t i = begin;i < cmd.size();++i)
            files << QString::fromUtf8(cmd[i].c_str());
        return files;
    };
    auto select_dir = [&](const QString& title,QString initial = {})
    {
        if(cmd.size() >= 2)
            return QString::fromUtf8(cmd[1]);
        return QFileDialog::getExistingDirectory(
            this,title,initial.isEmpty() ? work_dir() : initial);
    };
    auto select_images = [&](const QString& filter,bool single = false)
    {
        if(cmd.size() >= 2)
            return get_files();
        if(!single)
            return tipl::qt::open_image_files(this,work_dir(),filter);
        auto file = tipl::qt::open_image_file(this,work_dir(),filter);
        return file.isEmpty() ? QStringList() : QStringList{file};
    };

    if(cmd[0] == "list_recent_fib" ||
       cmd[0] == "list_recent_src")
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        auto files = settings.value(
            cmd[0] == "list_recent_fib" ?
                "recentFibFileList" : "recentSrcFileList").toStringList();
        bool found = false;
        for(auto file : files)
            if(QFileInfo::exists(
                   file = QDir::fromNativeSeparators(file)))
            {
                tipl::out() << file.toStdString();
                found = true;
            }
        if(!found)
            tipl::out() << "no recent files";

        return true;
    }

    if(cmd[0] == "reset_tracking_settings" || cmd[0] == "reset_rendering_settings")
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        // as the tracking window's restore_tracking/restore_rendering: the saved values of these option groups go,
        // so the next window starts from options.txt, and each open window restores its own
        bool tracking = cmd[0] == "reset_tracking_settings";
        QStringList groups = tracking ? QStringList{"Tracking","Tracking_dT","Tracking_adv"} :
                             QStringList{"ROI","Rendering","show_slice","show_tract","show_region","show_device",
                                         "show_surface","show_label","show_odf","Tract_color","Region_color","Region_graph"};
        QFile options(":/data/options.txt");
        if(!options.open(QIODevice::ReadOnly|QIODevice::Text))
            return fail("cannot read the default options");
        settings.beginGroup("Rendering Options");
        for(const auto& line : QString(options.readAll()).split('\n'))
            if(auto list = line.split('/');list.size() >= 5 && groups.contains(list[0])) // group/title/id/type/default
                settings.remove(list[2]);
        settings.endGroup();
        for(auto* window : tracking_windows)
            window->command({tracking ? "restore_tracking" : "restore_rendering"});
        return true;
    }
    if(cmd[0] == "clear_work_dir_history" || cmd[0] == "restore_tracking_layout")
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        if(cmd[0] == "restore_tracking_layout") // as each tracking window's own Restore window layout
            for(auto* window : tracking_windows)
                window->restoreGeometry(default_geo),window->restoreState(default_state);
        else // only the current work directory stays listed; the list is saved on exit
        {
            auto current = ui->workDir->currentText();
            ui->workDir->clear();
            ui->workDir->addItem(current);
        }
        return true;
    }
    if(cmd[0] == "reset_settings")
    {
        if(cmd.size() != 1)
            return fail("reset_settings takes no arguments");
        settings.clear();
        settings.sync();
        return true;
    }

    if(cmd[0] == "set_work_dir") // the working directory (Work Dir list) and the current directory for relative paths
    {
        auto dir = select_dir(
            "Browse Directory",ui->workDir->currentText());
        if(dir.isEmpty())
            return true;
        if(!QFileInfo(dir).isDir() || !QDir::setCurrent(dir))
            return fail("cannot change directory to: "+dir.toStdString());
        add_work_dir(QDir::currentPath());
        tipl::out() << QDir::currentPath().toStdString();
        return true;
    }

    if(cmd[0] == "rename_dicom")
    {
        QStringList files;
        if(cmd.size() >= 2)
            files = get_files();
        else
        {
            files = QFileDialog::getOpenFileNames(
                         this,"Open DICOM files",work_dir(),"All files (*)");
            if(files.isEmpty())
                return true;
        }
        add_work_dir(QFileInfo(files[0]).absolutePath());
        tipl::progress prog("Rename DICOM Files");
        bool result = true;
        std::string dicom_error;
        for(int index = 0;prog(index,files.size());++index)
        {
            auto file = tipl::qt::to_path(files[index]);
            std::string error;
            if(rename_dicom(file,file.parent_path(),error).empty())
            {
                result = false;
                if(!error.empty())
                    dicom_error += (dicom_error.empty() ? std::string() : "\n")+error;
            }
        }
        if(tipl::prog_aborted)
            return true;
        return finish(result ? std::string() :
            dicom_error.empty() ? "one or more DICOM files could not be renamed" : dicom_error);
    }

    if(cmd[0] == "rename_dicom_dir")
    {
        auto dir = select_dir("Browse Directory");
        if(dir.isEmpty())
            return true;
        add_work_dir(dir);
        std::string dicom_error;
        rename_dicom_at_dir(tipl::qt::to_path(dir),tipl::qt::to_path(dir),dicom_error);
        return finish(dicom_error);
    }

    if(cmd[0] == "convert_dicom_dir")
    {
        auto dir = select_dir("Open directory");
        if(dir.isEmpty())
            return true;
        add_work_dir(dir);
        std::string dicom_error;
        if(!dicom2src_and_nii(tipl::qt::to_path(dir),false,dicom_error))
            return fail(dicom_error.empty() ? "DICOM conversion failed" : dicom_error);
        if(source == command_source::User)
            QMessageBox::information(this,QApplication::applicationName(),
                dicom_error.empty() ? "Finished." : QString::fromStdString("Finished with warnings:\n"+dicom_error));
        return true;
    }

    if(cmd[0] == "import_nifti_folder")
    {
        // one folder: a BIDS dataset (sub-* folders) goes to its derivatives folder, any other folder gets an SRC next to each NIfTI
        auto dir = select_dir("Open NIfTI or BIDS Folder");
        if(dir.isEmpty())
            return true;
        if(tipl::search_dirs(tipl::qt::to_path(dir),"sub-*").empty())
            return command({"nifti_dir_to_src",dir.toStdString()},source);
        return command({"bids_to_src",dir.toStdString(),(QDir(dir).path()+"/derivatives").toStdString()},source);
    }

    if(cmd[0] == "bids_to_src")
    {
        auto dir = select_dir("Open BIDS Folder");
        if(dir.isEmpty())
            return true;
        auto output_dir = cmd.size() >= 3 ? QString::fromUtf8(cmd[2]) :
                              QFileDialog::getExistingDirectory(
                                  this,"Please Specify the Output Folder",
                                  QDir(dir).path()+"/derivatives");
        if(output_dir.isEmpty())
            return true;
        if(!QDir(output_dir).exists() && !QDir().mkpath(output_dir))
            return fail("cannot create output folder: "+output_dir.toStdString());
        add_work_dir(dir);
        auto files = search_dwi_nii_bids(tipl::qt::to_path(dir));
        if(files.empty())
        {
            std::string message("cannot find bids nifti data");
            return fail(message);
        }
        std::sort(files.begin(),files.end());
        std::string src_error;
        nii2src(files,tipl::qt::to_path(output_dir),true,true,false,src_error);
        if(tipl::prog_aborted)
            return true;
        return finish(src_error);
    }

    if(cmd[0] == "nifti_dir_to_src")
    {
        auto dir = select_dir("Open directory");
        if(dir.isEmpty())
            return true;
        add_work_dir(dir);

        std::vector<std::filesystem::path> files;
        search_dwi_nii(tipl::qt::to_path(dir),files);
        if(files.empty())
            return fail("cannot find nifti data");

        std::vector<std::filesystem::path> selected;
        selected.reserve(files.size());
        bool yes_to_all = false,no_to_all = false;
        auto output_dir = tipl::qt::to_path(dir);
        for(const auto& nii : files)
        {
            auto src = output_dir/tipl::remove_all_suffix(nii.filename());
            src += ".sz";
            if(std::filesystem::exists(src) && !yes_to_all)
            {
                if(no_to_all)
                    continue;
                auto result = QMessageBox::information(
                    this,QApplication::applicationName(),
                    QString("%1 exists, overwrite?").arg(
                        QString::fromUtf8(src.filename().u8string().c_str())),
                    QMessageBox::Yes|QMessageBox::YesToAll|
                    QMessageBox::No|QMessageBox::NoToAll|QMessageBox::Cancel);
                if(result == QMessageBox::Cancel)
                    return true;
                if(result == QMessageBox::YesToAll)
                    yes_to_all = true;
                if(result == QMessageBox::NoToAll)
                    no_to_all = true;
                if(result == QMessageBox::No || result == QMessageBox::NoToAll)
                    continue;
            }
            selected.push_back(nii);
        }
        std::string src_error;
        nii2src(selected,output_dir,false,true,false,src_error);
        if(tipl::prog_aborted)
            return true;
        return finish(src_error);
    }

    if(cmd[0] == "open_src")
    {
        auto files = select_images(
            "Src files (*.sz *src.gz);;Histology images (*.jpg *.tif);;All files (*)");
        if(files.isEmpty())
            return true;
        add_work_dir(QFileInfo(files[0]).absolutePath());
        if(!loadSrc(files))
            return fail(error_msg);
        return true;
    }

    if(cmd[0] == "open_dwi_nifti" ||
       cmd[0] == "open_dwi_dicom" ||
       cmd[0] == "open_dwi_2dseq")
    {
        bool nifti = cmd[0] == "open_dwi_nifti";
        auto files = select_images(
            nifti ? "NIFTI files (*.nii *.nii.gz);;All files (*)" :
            cmd[0] == "open_dwi_dicom" ?
                "DICOM files (*.dcm);;All files (*)" :
                "2dseq files (2dseq);;FDF files (*.fdf);;NRRD Files (*.nrrd);;All files (*)",
            nifti);
        if(files.isEmpty())
            return true;
        open_DWI(files);
        return true;
    }

    if(cmd[0] == "open_src_dir")
    {
        auto dir = select_dir("Open directory");
        if(dir.isEmpty())
            return true;
        add_work_dir(dir);
        if(!loadSrc(search_files(dir,"*src.gz") << search_files(dir,"*.sz")))
            return fail(error_msg);
        return true;
    }

    if(cmd[0] == "open_fib" || cmd[0] == "open_structural_tracking")
    {
        QString file;
        if(cmd.size() == 2)
            file = QString::fromUtf8(cmd[1]);
        else
        {
            auto filter = cmd[0] == "open_fib" ?
                          "Fib files (*.fz *fib.gz *.dz);;All files (*)" :
                          "Image files (*nii.gz *.nii 2dseq);;All files (*)";
            file = tipl::qt::open_image_file(
                            this,ui->workDir->currentText(),filter);
            if(file.isEmpty())
                return true;
            add_work_dir(QFileInfo(file).absolutePath());
        }
        return loadFib(file);
    }

    if(cmd[0] == "open_template")
    {
        QString template_name;
        if(cmd.size() == 2)
            template_name = QString::fromUtf8(cmd[1]);
        else
        {
            auto* item = ui->template_list->currentItem();
            if(!item)
                return true;
            template_name = item->text();
        }
        return open_template(template_name);
    }

    if(cmd[0] == "create_db_files" || cmd[0] == "create_db_dir")
    {
        // FIB files picked here (or given as arguments) open Create database with its subject list filled
        QStringList files;
        if(cmd[0] == "create_db_files")
            files = cmd.size() >= 2 ? get_files() :
                    tipl::qt::open_image_files(this,work_dir(),"Fib files (*.fz *fib.gz);;All files (*)");
        else
        {
            auto dir = select_dir("Open FIB Folder");
            if(dir.isEmpty())
                return true;
            files = search_files(dir,"*.fz");
            if(files.isEmpty())
                return fail("no FIB files (*.fz) in "+dir.toStdString());
        }
        if(files.isEmpty())
            return true;
        add_work_dir(QFileInfo(files[0]).absolutePath());
        auto* window = new CreateDBDialog(this,true);
        window->setAttribute(Qt::WA_DeleteOnClose);
        window->show();
        window->add_files(files);
        return true;
    }

    if(cmd[0] == "create_db" || cmd[0] == "create_average")
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        auto* window = new CreateDBDialog(this,cmd[0] == "create_db");
        window->setAttribute(Qt::WA_DeleteOnClose);
        window->show();
        return true;
    }

    if(cmd[0] == "open_db" || cmd[0] == "open_connectometry")
    {
        QString file;
        if(cmd.size() == 2)
            file = QString::fromUtf8(cmd[1]);
        else
        {
            file = tipl::qt::open_image_file(this,ui->workDir->currentText(),"Database (*.dz *db.fz *db?fib.gz);;All files (*)");
            if (file.isEmpty())
                return true;
        }
        std::shared_ptr<group_connectometry_analysis> database;
        {
            add_work_dir(QFileInfo(file).absolutePath());
            database = std::make_shared<group_connectometry_analysis>();
            tipl::progress prog_("reading connectometry db");
            if(!database->load_database(file.toStdString().c_str()))
                return fail(database->error_msg);
        }
        if(file.endsWith(".dz"))
            addRecent(file,"recentDbFileList");

        if(cmd[0] == "open_db")
        {
            auto* window = new db_window(this,database);
            window->setWindowTitle(file);
            window->setAttribute(Qt::WA_DeleteOnClose);
            window->show();
        }
        else
        {
            auto* window = new group_connectometry(this,database,file);
            window->setWindowTitle(file);
            report_and_target_window(window);
            window->setAttribute(Qt::WA_DeleteOnClose);
            window->show();
        }
        return true;
    }

    if(cmd[0] == "open_auto_track" ||
       cmd[0] == "open_nonlinear_registration" ||
       cmd[0] == "open_xnat")
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        QWidget* window =
            cmd[0] == "open_auto_track" ?
                static_cast<QWidget*>(new auto_track(this)) :
            cmd[0] == "open_nonlinear_registration" ?
                static_cast<QWidget*>(new RegToolBox(this)) :
                static_cast<QWidget*>(new xnat_dialog(this));
        window->setAttribute(Qt::WA_DeleteOnClose);
        window->showNormal();
        return true;
    }

    if(cmd[0] == "open_console")
    {
        if(cmd.size() != 1)
            return fail("open_console takes no arguments");
        static Console* console_window = nullptr;
        if(!console_window)
            console_window = new Console(this);
        console_window->showNormal();
        return true;
    }

    if(tipl::begins_with(cmd[0],"clear_recent_")) // clear_recent_src, _fib, _db, _image
    {
        if(cmd.size() != 1)
            return fail(cmd[0]+" takes no arguments");
        auto type = QString::fromStdString(cmd[0].substr(13));
        for(const auto& each : type == "all" ? QStringList{"src","fib","db","image"} : QStringList{type}) // clear_recent_all: every list
            settings.setValue("recent"+each.left(1).toUpper()+each.mid(1)+"FileList",QStringList());
        updateRecentList();
        for(auto* button : {ui->open_selected_src,ui->open_selected_fib}) // updateRecentList() drops every selection
            button->setEnabled(false);
        return true;
    }

    if(cmd[0] == "show_qc_nii" || cmd[0] == "show_qc_src" || cmd[0] == "show_qc_fib" ||
       cmd[0] == "save_qc_nii" || cmd[0] == "save_qc_src" || cmd[0] == "save_qc_fib")
    {
        bool save = tipl::begins_with(cmd[0],"save_");
        bool nii = tipl::contains(cmd[0],"nii"),src = tipl::contains(cmd[0],"src");
        QString filter = nii ? "NIFTI files (*.nii *nii.gz);;All files (*)" :
                          src ? "Src files (*.sz *src.gz);;All files (*)" :
                                "Fib files (*.fz *fib.gz);;All files (*)";
        std::string save_path;
        QStringList filenames;
        if(save)
        {
            if(cmd.size() < 2 || cmd[1].empty())
                return fail("usage: "+cmd[0]+" <output file path> [input files...]");
            save_path = cmd[1];
            filenames = cmd.size() >= 3 ? get_files(2) : tipl::qt::open_image_files(this,work_dir(),filter);
        }
        else
            filenames = select_images(filter);
        if(filenames.isEmpty())
            return true;
        std::vector<std::filesystem::path> files;
        files.reserve(filenames.size());
        for(const auto& file : filenames)
            files.push_back(tipl::qt::to_path(file));
        tipl::progress prog(nii ? "checking NIFTI files" :
                            src ? "checking SRC files" : "checking FIB files");
        auto result = nii ? quality_check_nii_files(files) :
                      src ? quality_check_src_files(files,false,false,0) :
                            quality_check_fib_files(files);
        if(save)
        {
            tipl::out() << "save " << save_path;
            if(!tipl::write_text_file(save_path,result,tipl::error()))
                return fail("cannot write to "+save_path);
        }
        else if(source == command_source::AI)
            tipl::out() << result;
        else
            show_info_dialog(nii ? "NIFTI report" : src ? "SRC report" : "FIB report",result);
        return true;
    }

    if(cmd[0] == "run_cli")
        return ai_run_cli(cmd,error_msg);
    if(cmd[0] == "open_image")
    {
        auto files = select_images(
            "image files (*.nii *.nii.gz *.dcm *.nhdr *.nrrd 2dseq);;All files (*)");
        if(files.isEmpty())
            return true;
        add_work_dir(QFileInfo(files[0]).absolutePath());
        auto* window = new view_image(this);
        window->setAttribute(Qt::WA_DeleteOnClose);
        if(!window->open(files))
        {
            auto message = window->error_msg;
            delete window;
            return fail(message);
        }
        addRecent(files[0],"recentImageFileList");
        report_and_target_window(window);
        window->show();
        return true;
    }
    if(cmd[0] == "open_ai")
    {
        if(cmd.size() != 1)
            return fail("open_ai takes no arguments");
        if(!property("ai_available").toBool())
            return fail("AI Agents are unavailable because another DSI Studio instance is running.");
        ai_agent->showNormal();
        ai_agent->raise();
        ai_agent->activateWindow();
        return true;
    }
    if(cmd[0] == "voice")
    {
        if(cmd.size() != 2 || cmd[1].empty())
            return fail("usage: voice <text>");
        auto text = QString::fromUtf8(cmd[1].c_str());
        auto os_speak = [](const QString& text)
        {
#ifdef Q_OS_MACOS
            return QProcess::startDetached("/usr/bin/say",{text});
#elif defined(Q_OS_LINUX)
            return QProcess::startDetached("spd-say",{"--",text});
#else
            return false;
#endif
        };
        // a natural voice by edge-tts in a persistent python process; a newer line cuts the one playing and drops
        // those waiting, so the voice keeps up with a user who is ahead; it prints back what it cannot speak for the system voice
        auto* process = findChild<QProcess*>("voice_process",Qt::FindDirectChildrenOnly);
        if(!process || process->state() == QProcess::NotRunning)
        {
            delete process;
#ifdef Q_OS_WIN
            auto python = QStandardPaths::findExecutable("python");
#elif defined(Q_OS_MACOS)
            auto python = QStandardPaths::findExecutable("python3",{"/opt/homebrew/bin","/usr/local/bin"});
#else
            auto python = QStandardPaths::findExecutable("python3");
#endif
            if(python.isEmpty())
                return os_speak(text) || fail("cannot start speech: install Python");
            if(QProcess::execute(python,{"-c","import edge_tts"}) && ai_agent &&
               ai_agent->approve("Install edge-tts for a natural voice",python+" -m pip install edge-tts"))
                QProcess::startDetached(python,{"-m","pip","install","edge-tts"});
            process = new QProcess(this);
            process->setObjectName("voice_process");
            process->setStandardErrorFile(QProcess::nullDevice());
            connect(process,&QProcess::readyReadStandardOutput,this,[process,os_speak]()
            {
                while(process->canReadLine())
                    os_speak(QString::fromUtf8(process->readLine()).trimmed());
            });
            process->start(python,{"-X","utf8","-u","-c",
                "import json,os,queue,subprocess,sys,tempfile,threading,time\n"
                "tmp=os.path.join(tempfile.gettempdir(),'dsi_voice.mp3')\n"
                "lines=queue.Queue()\n"
                "def read():\n"
                "    for raw in sys.stdin.buffer:\n"
                "        lines.put(json.loads(raw)[0])\n"
                "    lines.put(None)\n"
                "threading.Thread(target=read,daemon=True).start()\n"
                "def play():\n"
                "    if sys.platform=='win32':\n"
                "        import ctypes\n"
                "        mci=ctypes.windll.winmm.mciSendStringW\n"
                "        mode=ctypes.create_unicode_buffer(16)\n"
                "        mci(f'open \"{tmp}\" type mpegvideo alias v',None,0,0)\n"
                "        if mci('play v',None,0,0):\n"
                "            mci('close v',None,0,0)\n"
                "            raise OSError()\n"
                "        while lines.empty() and not mci('status v mode',mode,16,0) and mode.value=='playing':\n"
                "            time.sleep(0.05)\n"
                "        mci('close v',None,0,0)\n"
                "    else:\n"
                "        p=subprocess.Popen(['afplay',tmp] if sys.platform=='darwin' else\n"
                "                           ['ffplay','-nodisp','-autoexit','-loglevel','quiet',tmp])\n"
                "        while lines.empty() and p.poll() is None:\n"
                "            time.sleep(0.05)\n"
                "        p.kill()\n"
                "        if p.wait()>0:\n"
                "            raise OSError()\n"
                "while True:\n"
                "    t=lines.get()\n"
                "    while not lines.empty():\n"
                "        t=lines.get()\n"
                "    if t is None:\n"
                "        break\n"
                "    try:\n"
                "        import edge_tts\n"
                "        edge_tts.Communicate(t,'en-US-AvaNeural').save_sync(tmp)\n"
                "        play()\n"
                "    except Exception:\n"
                "        print(t,flush=True)\n"});
        }
        auto line = QJsonDocument(QJsonArray{text}).toJson(QJsonDocument::Compact)+'\n';
        return process->write(line) == line.size() || os_speak(text) || fail("cannot start speech");
    }
    auto approve = [&](const QString& title,const QString& request,bool) // every AI file write or shell command needs the local user's approval
    {
        return source != command_source::AI || (ai_agent && ai_agent->approve(title,request));
    };
    if(cmd[0] == "write_text_file" || cmd[0] == "patch_text_file")
        return ai_write_text_file(cmd,approve,error_msg);
    if(cmd[0] == "run_shell")
        return ai_run_shell(cmd,approve,error_msg,[&](qint64 pid){ai_agent->web_step("running",{},pid);});
    return fail("unknown command: "+cmd[0]);
}
