#include <QFileDialog>
#include <QInputDialog>
#include <QStringListModel>
#include <QMessageBox>
#include <fstream>
#include "createdbdialog.h"
#include "ui_createdbdialog.h"
#include "fib_data.hpp"
#include "connectometry/group_connectometry_analysis.h"
#include "image_model.hpp"


CreateDBDialog::CreateDBDialog(QWidget *parent,bool create_db_) :
    QDialog(parent),
    create_db(create_db_),
    dir_length(0),
    ui(new Ui::CreateDBDialog)
{
    ui->setupUi(this);
    ui->group_list->setModel(new QStringListModel);
    ui->group_list->setSelectionModel(new QItemSelectionModel(ui->group_list->model()));
    if(!create_db)
    {
        setWindowTitle("Create template");
        ui->movedown->hide();
        ui->moveup->hide();
        ui->create_data_base->setText("Create template");
        ui->subject_list_group->setTitle("Select subject FIB files");
    }
}

CreateDBDialog::~CreateDBDialog()
{
    delete ui;
}

void CreateDBDialog::on_close_clicked()
{
    close();
}

void CreateDBDialog::update_list(void)
{
    dir_length = 0;
    for(size_t i = 0;i < group.size();)
        if(group[i].endsWith("db.fib.gz") || group[i].endsWith("db.fz") || group[i].endsWith("dz") ||
           (QFileInfo(group[0]).completeSuffix() != QFileInfo(group[i]).completeSuffix()))
            group.removeAt(i);
        else
            ++i;
    if(group.size() > 1)
    {
        QDir dir1(QFileInfo(group[0]).dir()),dir2(QFileInfo(group[group.size()-1]).dir());
        if(dir1.absolutePath() == dir2.absolutePath())
            dir_length = 0;
        else
        while(dir1.cdUp() && dir2.cdUp())
        {
            if(dir1.absolutePath() == dir2.absolutePath())
            {
                dir_length = dir1.absolutePath().length()+1;
                break;
            }
        }
    }    
    if(create_db && !group.empty() && sample_fib != group[0] && !tipl::ends_with(group[0].toStdString(),{".nii.gz",".nii"}))
    {
        sample_fib = group[0];
        if(create_db)
        {
            fib_data fib;
            if(!fib.load_from_file(sample_fib.toStdString()))
            {
                QMessageBox::critical(this,"ERROR",fib.error_msg.c_str());
                raise(); // for Mac
                return;
            }
            fib.apply_matched_template();
            template_reso = fib.vs[0];
            template_id = fib.template_id;
        }
    }
    if(ui->output_file_name->text().isEmpty())
        update_output_file_name();

    QStringList filenames;
    for(unsigned int index = 0;index < group.size();++index)
        filenames << QFileInfo(group[index]).baseName();
    ((QStringListModel*)ui->group_list->model())->setStringList(filenames);

    raise(); // for Mac
}
void CreateDBDialog::on_group1open_clicked()
{
    QStringList filenames = tipl::qt::open_image_files(this,"",
                                     create_db ?
                                     "Fib Files (*.fz *fib.gz);;fMRI BOLD (*nii *nii.gz);;All Files (*)" :
                                     "Fib Files (*.fz *fib.gz);;NIFTI Files (*nii *nii.gz);;All Files (*)");
    if (filenames.isEmpty())
        return;
    add_files(filenames);
}
void CreateDBDialog::add_files(const QStringList& files)
{
    group << files;
    update_list();
    update_output_file_name();
}

void CreateDBDialog::on_group1delete_clicked()
{
    QModelIndexList indexes = ui->group_list->selectionModel()->selectedRows();
    if(!indexes.count())
        return;
    group.erase(group.begin()+indexes.first().row());
    update_list();
}


void CreateDBDialog::on_moveup_clicked()
{
    QModelIndexList indexes = ui->group_list->selectionModel()->selectedRows();
    if(!indexes.count() || indexes.first().row() == 0)
        return;
    #ifdef QT6_PATCH
        group.swapItemsAt(indexes.first().row(),indexes.first().row()-1);
    #else
        group.swap(indexes.first().row(),indexes.first().row()-1);
    #endif
    update_list();
    ui->group_list->selectionModel()->select(ui->group_list->model()->index(indexes.first().row()-1,0),
                                             QItemSelectionModel::Select);
}

void CreateDBDialog::on_movedown_clicked()
{
    QModelIndexList indexes = ui->group_list->selectionModel()->selectedRows();
    if(!indexes.count() || indexes.first().row() == group.size()-1)
        return;
    #ifdef QT6_PATCH
        group.swapItemsAt(indexes.first().row(),indexes.first().row()+1);
    #else
        group.swap(indexes.first().row(),indexes.first().row()+1);
    #endif
    update_list();
    ui->group_list->selectionModel()->select(ui->group_list->model()->index(indexes.first().row()+1,0),
                                             QItemSelectionModel::Select);
}

void CreateDBDialog::on_sort_clicked()
{
    if(group.empty())
        return;
    group.sort();
    update_list();
}


void CreateDBDialog::on_open_list1_clicked()
{
    QString filename = QFileDialog::getOpenFileName(
                                 this,
                                 "Open text file",
                                 "",
                                 "Text files (*.txt);;All files (*)" );
    if(filename.isEmpty())
        return;
    group.clear();
    for(const auto& line: tipl::read_text_file(tipl::qt::to_path(filename)))
        group << line.c_str();
    update_list();
}

void CreateDBDialog::on_save_list1_clicked()
{
    QString filename = QFileDialog::getSaveFileName(
                                 this,
                                 "Open text file",
                                 "",
                                 "Text files (*.txt);;All files (*)" );
    if(filename.isEmpty())
        return;

    std::ofstream out(tipl::qt::to_path(filename));
    for(int index = 0;index < group.size();++index)
        out << group[index].toStdString().c_str() << std::endl;
}

QStringList search_files(QString dir,QString filter);
void CreateDBDialog::on_open_dir1_clicked()
{
    QString dir = QFileDialog::getExistingDirectory(
                                this,
                                "Open directory",
                                "");
    if(dir.isEmpty())
        return;
    group << search_files(dir,"*.fz");
    update_list();
}

void CreateDBDialog::on_select_output_file_clicked()
{
    QString filename = tipl::qt::save_image_file(this,"","FIB files (*.fz *fib.gz);;NIFTI Files(*nii.gz);;SRC files (*.sz);;All files (*)");
    if(filename.isEmpty())
        return;
#ifdef __APPLE__
// fix the Qt double extension bug here
    if(QFileInfo(filename).completeSuffix().contains("fib.gz"))
        filename = QFileInfo(filename).absolutePath() + "/" + QFileInfo(filename).baseName() + "fib.gz";
#endif
    ui->output_file_name->setText(filename);
}
bool odf_average(const std::filesystem::path& out_name,std::vector<std::filesystem::path>& file_names,std::string& error_msg);
int db(tipl::program_option<tipl::out>& po);
void CreateDBDialog::on_create_data_base_clicked()
{
    if(ui->output_file_name->text().isEmpty())
    {
        QMessageBox::critical(this,"ERROR","Please assign output file");
        return;
    }
    if(group.empty())
    {
        QMessageBox::critical(this,"ERROR","Please assign subject files");
        return;
    }

    if(create_db && tipl::ends_with(group[0].toStdString(),{".nii.gz",".nii"})) // fMRI .dz from one 4D BOLD; events and TR can be specified later
    {
        tipl::program_option<tipl::out> po;
        po.set("source",group[0].toStdString());
        po.set("output",ui->output_file_name->text().toStdString());
        if(group.size() != 1)
            QMessageBox::critical(this,"ERROR","Please assign one 4D BOLD file");
        else if(db(po))
            QMessageBox::critical(this,"ERROR","Cannot create the fMRI database");
        else
            QMessageBox::information(this,QApplication::applicationName(),"database created");
    }
    else if(create_db)
    {
        std::vector<std::filesystem::path> name_list;
        for(auto each : group)
            name_list.push_back(tipl::qt::to_path(each));

        fib_data fib;
        if(!fib.load_template_fib(template_id,template_reso) ||
           !fib.db.create_db(name_list,{}) ||
           !fib.save_to_file(tipl::qt::to_path(ui->output_file_name->text())))
        {
            if(!fib.error_msg.empty())
                QMessageBox::critical(this,"ERROR",fib.error_msg.c_str());
        }
        else
            QMessageBox::information(this,QApplication::applicationName(),"database created");
    }
    else
    {
        std::vector<std::filesystem::path> name_list(group.count());
        for (unsigned int index = 0;index < group.count();++index)
            name_list[index] = tipl::qt::to_path(group[index]);

        std::string error_msg;
        if(!odf_average(tipl::qt::to_path(ui->output_file_name->text()),name_list,error_msg))
        {
            if(!error_msg.empty())
                QMessageBox::critical(this,"ERROR",error_msg.c_str());
        }
        else
            QMessageBox::information(this,QApplication::applicationName(),"File created");
    }
    raise(); // for Mac
}



void CreateDBDialog::update_output_file_name(void)
{
    if(!group.empty())
    {
        std::string front = group.front().toStdString();
        std::string back = group.back().toStdString();
        QString base_name = std::string(front.begin(),
                        std::mismatch(front.begin(),front.begin()+
                        int64_t(std::min(front.length(),back.length())),back.begin()).first).c_str();
        if(create_db)
            ui->output_file_name->setText(base_name.remove(".nii.gz") + ".dz");
        else
            ui->output_file_name->setText(base_name + (std::filesystem::exists(tipl::remove_all_suffix(front)+".bval") ? ".avg.sz" :
                                                       tipl::ends_with(front,{".nii.gz",".nii"}) ? ".nii.gz" : ".avg.fz"));
    }
}

