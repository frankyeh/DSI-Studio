#include <QDir>
#include <QDate>
#include <QDateTime>
#include <QCoreApplication>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QHeaderView>
#include <QInputDialog>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QNetworkReply>
#include <QProgressDialog>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QTextStream>
#include <QTimer>
#include <QUrlQuery>
#include <QVBoxLayout>
#include <QTimer>
#include <set>
#include <functional>

#include "fiber_data_hub.hpp"
#include "ui_fiber_data_hub.h"
#include "mainwindow.h"
#include "connectometry/db_window.h"
#include "connectometry/group_connectometry.hpp"
#include "connectometry/group_connectometry_analysis.h"

extern QString access_token; // github token received at registration

FiberDataHub::FiberDataHub(MainWindow* parent):
    QMainWindow(parent),main_window(*parent),ui(new Ui::FiberDataHub)
{
    // Initialize interface
    {
        ui->setupUi(this);
        ui->github_release_note->setCurrentIndex(0);
        ui->github_open_file->setVisible(false);
        ui->github_open_file_mode->setVisible(false);
        ui->download_dir->setText(main_window.work_dir());
        ui->github_note->setReadOnly(true);
        ui->github_note->setOpenExternalLinks(true);
        hub_source = new QComboBox(ui->github_release_note);
        hub_source->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        hub_source->setToolTip("Fiber Data Hub source");
        ui->github_release_note->setCornerWidget(hub_source,Qt::TopRightCorner);
        connect(hub_source,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int idx)
        {
            if(idx < 0 || !fetch_github)
                return;
            ui->github_release_files->setRowCount(0);
            ui->file_count->clear();
            for(int tab = ui->github_release_note->count()-1;tab > 0;--tab)
                ui->github_release_note->removeTab(tab);
            github_tsv_link.resize(1);
            on_github_repo_currentIndexChanged(ui->github_repo->currentIndex());
            on_github_release_files_itemSelectionChanged();
        });
    }

    downloads.get = [this](const QString& url){return main_window.get(url);};
    downloads.on_progress = [this](const QString& url){downloads.paint(ui->github_release_files,4,0,url);};
    downloads.on_change = [this](void){on_github_release_files_itemSelectionChanged();};
    downloads.on_finished = [this](const QString& error)
    {
        if(!error.isEmpty())
            QMessageBox::critical(this,"ERROR",error);
    };

    if(!initialize())
        QMessageBox::warning(this,"Fiber Data Hub",QString::fromStdString(error_msg));
}

FiberDataHub::~FiberDataHub()
{
    delete ui;
}

// adds the repositories under data-restricted, called again by the main window once registration returns the token
void FiberDataHub::list_restricted_repos(void)
{
    if(access_token.isEmpty())
        return;
    auto reply = main_window.get(QUrl("https://api.github.com/orgs/data-restricted/repos?type=all&per_page=100"));
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply]
    {
        if(reply->error() != QNetworkReply::NoError)
            return void(tipl::warning() << "cannot list data-restricted repositories: " << reply->errorString().toStdString());
        for(const auto& each : QJsonDocument::fromJson(reply->readAll()).array())
            if(auto repo = each.toObject().value("full_name").toString();ui->github_repo->findData(repo) < 0)
                ui->github_repo->addItem(repo,repo); // the name contains "restricted", so its files are fetched with the token
    });
}

const FiberDataHub::hub_source_info& FiberDataHub::current_source(void) const
{
    static const hub_source_info fallback{"github","GitHub Releases","github_releases","https://api.github.com"};
    int idx = hub_source ? hub_source->currentIndex() : -1;
    if(idx >= 0 && size_t(idx) < hub_sources.size())
        return hub_sources[size_t(idx)];
    return hub_sources.empty() ? fallback : hub_sources.front();
}

QString FiberDataHub::cache_file(const QString& key) const
{
    QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)+"/fiber_data_hub";
    QDir().mkpath(dir);
    return dir+"/"+QString(key).replace('/','_').replace(':','_')+".json";
}

QString FiberDataHub::asset_url(const QJsonObject& asset,bool is_restricted) const
{
    const auto& src = current_source();
    if(is_restricted)
        return src.type == "github_releases" ? asset.value("url").toString() : QString();
    if(auto u = asset.value("urls").toObject().value(src.id).toString();!u.isEmpty())
        return u;
    if(src.type == "flat_http")
    {
        QString path = asset.value("path").toString();
        if(!path.isEmpty() && !src.base.isEmpty())
            for(const auto& m : asset.value("mirrors").toArray())
                if(m.toString() == src.id)
                    return src.base+"/"+QString::fromUtf8(QUrl::toPercentEncoding(path,"/"));
    }
    if(src.type == "github_releases")
        return asset.value("browser_download_url").toString();
    return {};
}

void FiberDataHub::get_first(QStringList urls,std::function<void(QByteArray,QString)> done,
                             std::function<bool(const QByteArray&)> accept,int timeout_ms)
{
    if(urls.isEmpty())
        return done({},"No source URL available");
    auto reply = main_window.get(urls.takeFirst());
    if(!reply)
        return urls.isEmpty() ? done({},"Network request failed") : get_first(urls,std::move(done),std::move(accept),timeout_ms);
    QTimer::singleShot(timeout_ms,reply.get(),&QNetworkReply::abort);
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply,urls,done = std::move(done),accept = std::move(accept),timeout_ms](void) mutable
    {
        auto err_code = reply->error();
        auto data = err_code == QNetworkReply::NoError ? reply->readAll() : QByteArray();
        QString err = err_code == QNetworkReply::NoError ? QString() :
                      err_code == QNetworkReply::OperationCanceledError ? QString("Network timeout") : showQNetworkReplyError(reply.get());
        reply.reset();
        if(err.isEmpty() && (!accept || accept(data)))
            return done(std::move(data),QString());
        if(err.isEmpty())
            err = "Invalid response format";
        if(!urls.isEmpty())
        {
            tipl::warning() << err.toStdString() << ", trying " << urls.first().toStdString();
            return get_first(urls,std::move(done),std::move(accept),timeout_ms);
        }
        done({},err);
    });
}

void FiberDataHub::finish_catalog(const QString& key,const QJsonArray& list,const QString& date,const QString& err)
{
    ui->load_tags->setEnabled(true);
    bool is_current = key == cache_key(ui->github_repo->currentData().toString());
    if(!err.isEmpty())
    {
        if(auto it = tags.find(key);it != tags.end() && it->second.isEmpty())
            tags.erase(it),dates.erase(key);
        if(is_current)
            ui->tag_date->setText("Unavailable");
        return void(QMessageBox::critical(this,"ERROR",err));
    }
    tags[key] = list;
    dates[key] = date.isEmpty() ? QDate::currentDate().toString("yyyy/MM/dd") : date;
    tipl::out() << "saving file list of " << key.toStdString();
    QJsonObject saved;
    saved["date"] = dates[key];
    saved["tags"] = tags[key];
    QFile f(cache_file(key));
    if(f.open(QFile::WriteOnly))
        f.write(QJsonDocument(saved).toJson(QJsonDocument::Compact));
    if(is_current)
        QTimer::singleShot(0,this,[this](){on_github_repo_currentIndexChanged(ui->github_repo->currentIndex());});
}

bool FiberDataHub::initialize()
{
    if(fetch_github)
        return ui->github_repo->count();

    auto fail = [&](const QString& msg)
    {
        fetch_github = false;
        error_msg = msg.toStdString();
        return false;
    };

    // returns cached setting (triggering a background refresh when valid), or blocks on the first valid URL
    auto sync_setting = [&](const char* setting_key,const QStringList& urls,
                            std::function<bool(const QByteArray&)> accept,QString& err) -> QByteArray
    {
        QByteArray cached = settings.value(setting_key).toString().toUtf8();
        if(urls.isEmpty())
            return cached;
        if(accept(cached))
        {
            get_first(urls,[this,setting_key](QByteArray data,QString e)
            {
                if(e.isEmpty())
                    settings.setValue(setting_key,QString::fromUtf8(data));
            },std::move(accept));
            return cached;
        }
        for(int i = 0;i < urls.size();++i)
        {
            auto reply = main_window.get(urls[i]);
            if(!reply)
            {
                err = "Network request failed";
                continue;
            }
            QEventLoop loop;
            connect(reply.get(),&QNetworkReply::finished,&loop,&QEventLoop::quit);
            QTimer::singleShot(30000,&loop,&QEventLoop::quit);
            loop.exec();
            if(!reply->isFinished())
                reply->abort(),err = "Network timeout";
            else if(reply->error() != QNetworkReply::NoError)
                err = showQNetworkReplyError(reply.get());
            else if(auto data = reply->readAll();accept(data))
            {
                err.clear();
                settings.setValue(setting_key,QString::fromUtf8(data));
                return data;
            }
            else
                err = "Invalid response format";
            if(i+1 < urls.size())
                tipl::warning() << err.toStdString() << ", trying " << urls[i+1].toStdString();
        }
        return {};
    };

    fetch_github = true;
    try
    {
        // Load or refresh sources.json and populate top-right source selector
        QJsonObject sources_root;
        {
            QStringList src_urls = main_window.fiber_data_hub_sources_urls();
            if(src_urls.isEmpty())
                for(const auto& each : QJsonDocument::fromJson(settings.value("hub_sources").toString().toUtf8()).object().value("sources_mirrors").toArray())
                    if(auto u = each.toString();!u.isEmpty())
                        src_urls.push_back(u);

            QString src_err;
            auto valid_sources = [](const QByteArray& d){return !QJsonDocument::fromJson(d).object().value("sources").toArray().isEmpty();};
            if(auto data = sync_setting("hub_sources",src_urls,valid_sources,src_err);!data.isEmpty())
                sources_root = QJsonDocument::fromJson(data).object();
            else if(!src_err.isEmpty())
                tipl::warning() << "cannot load Fiber Data Hub sources: " << src_err.toStdString();

            hub_sources.clear();
            for(const auto& each : sources_root.value("sources").toArray())
            {
                auto obj = each.toObject();
                QString id = obj.value("id").toString(),name = obj.value("name").toString(),
                        type = obj.value("type").toString(),base = obj.value("base").toString();
                if(id.isEmpty())
                    continue;
                while(base.endsWith('/'))
                    base.chop(1);
                if(type == "github_releases" && base.isEmpty())
                    base = "https://api.github.com";
                hub_sources.push_back({id,name.isEmpty() ? id : name,type,base});
            }
            if(hub_sources.empty())
                hub_sources.push_back({"github","GitHub Releases","github_releases","https://api.github.com"});

            QSignalBlocker block_src(hub_source);
            hub_source->clear();
            for(const auto& each : hub_sources)
                hub_source->addItem(each.name);
            hub_source->adjustSize();
            ui->github_release_note->setCornerWidget(hub_source,Qt::TopRightCorner);
            hub_source->show();
        }

        // Download or update hub content
        QString url = main_window.fiber_data_hub_url(),content_err;
        bool has_source_repos = !sources_root.value("repos").toArray().isEmpty();
        QString content = QString::fromUtf8(sync_setting("hub_content",url.isEmpty() ? QStringList() : QStringList{url},
                                                         [](const QByteArray& d){return !d.isEmpty();},content_err));
        if(content.isEmpty() && !has_source_repos)
            return fail(content_err.isEmpty() ? QString("Fiber Data Hub URL is unavailable") : "Fiber Data Hub network error: "+content_err);
        if(content.isEmpty() && !content_err.isEmpty())
            tipl::warning() << "cannot load Fiber Data Hub note: " << content_err.toStdString();

        // Parse repository list and build hub note
        {
            QString md,line;
            md.reserve(content.size());
            ui->github_repo->clear();

            QSignalBlocker block(ui->github_repo);
            if(!content.isEmpty())
            {
                QTextStream in(&content);
                const QString mark = "](https://github.com/";

                for(bool first = true;in.readLineInto(&line);first = false)
                {
                    if(first)
                        continue;

                    int p = 0;
                    while(p < line.size() && line[p].isSpace())
                        ++p;
                    if(line.mid(p).startsWith("<img src"))
                        continue;

                    md += line+"\n";
                    if(!line.startsWith("- "))
                        continue;

                    int m = line.indexOf(mark);
                    if(m < 0)
                        continue;

                    int b = line.lastIndexOf('[',m);
                    int r = m+mark.size();
                    int s = line.indexOf('/',r);
                    int e = s < 0 ? -1 : line.indexOf('/',s+1);
                    if(e < 0 && s >= 0)
                        e = line.indexOf(')',s+1);

                    if(b >= 0 && e > s)
                        ui->github_repo->addItem(line.mid(b+1,m-b-1),line.mid(r,e-r));
                }
            }
            if(!ui->github_repo->count())
                for(const auto& each : sources_root.value("repos").toArray())
                {
                    auto obj = each.toObject();
                    QString id = obj.value("id").toString(),label = obj.value("label").toString();
                    if(!id.isEmpty())
                        ui->github_repo->addItem(label.isEmpty() ? id : label,id);
                }

            if(!ui->github_repo->count())
                return fail("No Fiber Data Hub repositories found");

            if(!md.isEmpty())
                ui->github_note->setMarkdown(md);
            on_github_repo_currentIndexChanged(0);
        }

        list_restricted_repos();
        return true;
    }
    catch(const std::exception& e)
    {
        return fail("Fiber Data Hub initialization failed: "+QString::fromUtf8(e.what()));
    }
    catch(...)
    {
        return fail("Fiber Data Hub initialization failed");
    }
}
bool FiberDataHub::command(const std::vector<std::string>& cmd)
{
    error_msg.clear();
    if(cmd.empty() || cmd[0].compare(0,4,"hub_"))
        return false;

    const std::string usage =
        "hub_repo | hub_tags <repo> | hub_files <repo> [tag] [text] [offset] [limit] | "
        "hub_open <repo> <tag> <file> | hub_show <repo> <tag> [file] | hub_download <repo> [tag] <file> <dir> "
        "(hub_open downloads one file if needed and opens it in a new window; hub_download only downloads, "
        "so use it for many files; [tag] and [text] empty means match all; [tag] and [text] are treated as regular expressions; "
        "hub_download's <file> is a wildcard pattern (*, ?, [...]), e.g. \"*.qsdr.fz\", matching every "
        "file in every matched tag, so one call can download many files; hub_open and hub_show take "
        "<tag> as an exact, single tag and <file> as an exact filename or the row index returned by hub_files)";

    auto fail = [&](const std::string& msg){error_msg = msg;return false;};
    auto arg = [&](size_t i){return QString::fromStdString(cmd[i]);};

    if(!initialize())
        return false;

    auto* repos = ui->github_repo;
    auto* tags = ui->github_tags;
    auto* files = ui->github_release_files;

    auto select_repo = [&]()
    {
        if(cmd.size() < 2)
            return fail(usage);
        int row = repos->findData(arg(1));
        if(row < 0)
            return fail("repository not found");
        repos->setCurrentIndex(row);
        on_github_repo_currentIndexChanged(row);
        return true;
    };

    auto select_tag = [&]()
    {
        if(cmd.size() < 3)
            return fail(usage);
        for(int row = 0;row < tags->rowCount();++row)
            if(tags->item(row,0)->text() == arg(2))
            {
                tags->setCurrentCell(row,0);
                on_github_tags_itemSelectionChanged();
                return true;
            }
        return fail("tag not found or still loading");
    };

    auto select_file = [&]()
    {
        if(cmd.size() < 4)
            return fail(usage);

        QString value = arg(3);
        int row = -1;
        for(int i = 0;i < files->rowCount();++i)
            if(files->item(i,0)->text() == value)
            {
                row = i;
                break;
            }

        if(row < 0)
        {
            bool ok;
            int index = value.toInt(&ok);
            if(ok && index >= 0 && index < files->rowCount())
                row = index;
        }
        if(row < 0)
            return fail("file not found: use the exact filename or index returned by hub_files");

        files->setCurrentCell(row,0);
        files->selectRow(row);
        on_github_release_files_itemSelectionChanged();
        return true;
    };

    // an empty pattern is itself a valid regex that matches every string,
    // so no separate "match all" case is needed
    auto make_re = [&](const QString& pattern,const char* what,bool& ok)
    {
        QRegularExpression re(pattern,QRegularExpression::CaseInsensitiveOption);
        if(!(ok = re.isValid()))
            error_msg = std::string("invalid ")+what+" pattern: "+pattern.toStdString();
        return re;
    };

    // select and visit every tag whose name matches tag_pattern (regex, empty = all);
    // fun returns false to stop iterating early (not an error)
    auto for_each_tag = [&](const QString& tag_pattern,auto&& fun)->bool
    {
        if(!tags->rowCount())
            return fail("repository data is loading; retry");
        bool ok = true;
        auto tag_re = make_re(tag_pattern,"tag",ok);
        if(!ok)
            return false;
        for(int trow = 0;trow < tags->rowCount();++trow)
        {
            QString tag_name = tags->item(trow,0)->text();
            if(!tag_re.match(tag_name).hasMatch())
                continue;
            tags->setCurrentCell(trow,0);
            on_github_tags_itemSelectionChanged();
            if(!fun(tag_name))
                break;
        }
        return true;
    };

    if(cmd[0] == "hub_repo")
    {
        for(int row = 0;row < repos->count();++row)
            tipl::out() << row << "\t" << repos->itemData(row).toString().toStdString();
        return true;
    }

    if(cmd[0] == "hub_tags")
    {
        if(!select_repo())
            return false;
        if(!tags->rowCount())
            return fail("repository data is loading; retry");
        for(int row = 0;row < tags->rowCount();++row)
            tipl::out() << row << "\t" << tags->item(row,0)->text().toStdString();
        return true;
    }

    if(cmd[0] == "hub_files")
    {
        if(!select_repo())
            return false;

        bool ok = true;
        auto text_re = make_re(cmd.size() > 3 ? arg(3) : QString(),"text",ok);
        if(!ok)
            return false;

        int offset = cmd.size() > 4 ? arg(4).toInt(&ok) : 0;
        if(!ok || offset < 0)
            return fail("invalid offset");

        bool has_limit = cmd.size() > 5;
        int limit = has_limit ? arg(5).toInt(&ok) : 0;
        if(!ok || limit < 0)
            return fail("invalid limit");

        tipl::out() << "index\ttag\tfile\tsize\tdownloaded";
        return for_each_tag(cmd.size() > 2 ? arg(2) : QString(),[&](const QString& tag_name)
        {
            QString path = QStandardPaths::writableLocation(QStandardPaths::TempLocation)+"/"+cur_tag+"/";
            for(int row = 0;row < files->rowCount();++row)
            {
                QString name = files->item(row,0)->text();
                if(!text_re.match(name).hasMatch())
                    continue;
                if(offset)
                {
                    --offset;
                    continue;
                }
                if(has_limit && !limit)
                    return false;
                tipl::out() << row << "\t" << tag_name.toStdString() << "\t" << name.toStdString() << "\t"
                            << files->item(row,1)->text().toStdString() << "\t"
                            << QFile::exists(path+name);
                if(has_limit)
                    --limit;
            }
            return true;
        });
    }

    if(cmd[0] == "hub_open")
    {
        if(!select_repo() || !select_tag() || !select_file())
            return false;
        on_github_open_file_clicked();
        return true;
    }

    if(cmd[0] == "hub_show")
    {
        if(!select_repo() || !select_tag())
            return false;
        if(cmd.size() < 4) // no file given: show the release note explaining what this tag's dataset is
        {
            tipl::out() << (notes[cur_tag].isEmpty() ?
                QString("(no release note for this tag)") : notes[cur_tag]).toStdString();
            return true;
        }
        if(!select_file())
            return false;
        auto row = files->currentRow();
        auto file_name = files->item(row,0)->text();
        if(!file_name.endsWith(".tsv"))
            return fail("not a .tsv file: "+file_name.toStdString());
        auto url = files->item(row,4)->text();
        tipl::out() << "downloading " << url.toStdString();
        auto reply = main_window.get(url);
        QEventLoop loop;
        QObject::connect(reply.get(),&QNetworkReply::finished,&loop,&QEventLoop::quit);
        loop.exec();
        if(reply->error() != QNetworkReply::NoError)
            return fail(("cannot download "+file_name+": "+reply->errorString()).toStdString());
        tipl::out() << QString::fromUtf8(reply->readAll()).toStdString();
        return true;
    }

    if(cmd[0] == "hub_download")
    {
        if(cmd.size() != 5)
            return fail(usage);
        if(!select_repo())
            return false;

        QDir dir(arg(4));
        if(!dir.exists())
        {
            if(!dir.mkpath("."))
                return fail("cannot create download directory");
            tipl::out() << "directory_created\t"
                        << QDir::fromNativeSeparators(dir.absolutePath()).toStdString();
        }

        ui->download_dir->setText(dir.path());
        ui->download_overwrite->setChecked(false);

        bool ok = true;
        auto file_re = make_re(QRegularExpression::wildcardToRegularExpression(arg(3)),"file",ok);
        if(!ok)
            return false;

        bool any = false;
        if(!for_each_tag(arg(2),[&](const QString& tag_name)
        {
            files->selectionModel()->clearSelection();
            for(int row = 0;row < files->rowCount();++row)
                if(file_re.match(files->item(row,0)->text()).hasMatch())
                    files->selectionModel()->select(files->model()->index(row,0),
                        QItemSelectionModel::Select | QItemSelectionModel::Rows);
            on_github_release_files_itemSelectionChanged();
            if(!files->selectionModel()->selectedRows().size())
            {
                tipl::out() << "skip\t" << tag_name.toStdString() << "\tno file matched: " << arg(3).toStdString();
                return true;
            }
            download_selected();
            any = true;
            return true;
        }))
            return false;
        while(downloads.busy(arg(1)))
            QCoreApplication::processEvents(QEventLoop::WaitForMoreEvents);
        return any || fail("no matching tag with a matching file found");
    }

    return fail(usage);
}
void FiberDataHub::on_github_repo_currentIndexChanged(int index)
{
    if(ui->github_repo->currentIndex() < 0 || !fetch_github)
        return;
    on_github_release_files_itemSelectionChanged(); // the download button follows the repo
    const auto& src = current_source();
    QString repo = ui->github_repo->currentData().toString();
    QString key = cache_key(repo);
    bool is_restricted = repo.contains("restricted");
    if(is_restricted && src.type == "flat_http")
    {
        notes.clear();
        assets.clear();
        ui->github_tags->setRowCount(0);
        ui->tag_date->setText("Not on "+src.name);
        return;
    }
    if(tags.find(key) == tags.end())
    {
        QFile f(cache_file(key));
        auto root = f.open(QFile::ReadOnly) ? QJsonDocument::fromJson(f.readAll()).object() : QJsonObject();
        if(!root.contains("tags"))
        {
            tags[key] = QJsonArray();
            dates[key] = QString();
            on_load_tags_clicked();
            return;
        }
        dates[key] = root["date"].toString();
        tags[key] = root["tags"].toArray();
    }

    notes.clear();
    assets.clear();
    ui->github_tags->setSortingEnabled(false);
    ui->github_tags->setRowCount(0);

    static const QRegularExpression split_tag("_[1-9][0-9]?$"); // <name>_1 ... <name>_99 aggregate into <name>
    std::map<QString,std::pair<QString,std::set<std::string> > > agg;
    for(const auto& release : tags[key])
    {
        auto object = release.toObject();
        auto tag = object.value("tag_name").toString().remove(split_tag);
        if(auto body = object.value("body").toString();!body.isEmpty() || notes[tag].isEmpty())
            notes[tag] = body;
        auto& agg_at_tag = agg[tag];
        if(auto title = object.value("name").toString();!title.isEmpty() || agg_at_tag.first.isEmpty())
            agg_at_tag.first = title;
        auto& names = agg_at_tag.second;
        for(const auto& each : object.value("assets").toArray())
        {
            auto asset = each.toObject();
            if(asset_url(asset,is_restricted).isEmpty())
                continue;
            assets[tag].append(each);
            auto fn = asset.value("name").toString().toStdString();
            if(fn.empty() || fn.back() != 'z' || tipl::ends_with(fn,{".db.fz",".dz"}))
                continue;
            names.insert(fn.substr(0,std::min(fn.find('_'),fn.find('.'))));
        }
    }
    ui->tag_date->setText(dates[key].isEmpty() ? "Loading..." : "Last sync:"+dates[key]);

    for(const auto& each : agg)
    {
        if(src.type == "flat_http" && assets[each.first].isEmpty())
            continue;
        int row = ui->github_tags->rowCount();
        ui->github_tags->insertRow(row);
        ui->github_tags->setItem(row,0,new QTableWidgetItem(each.first));
        ui->github_tags->setItem(row,1,new QTableWidgetItem(QString::number(each.second.second.size())));
        ui->github_tags->setItem(row,2,new QTableWidgetItem(QString::number(assets[each.first].size())));
        ui->github_tags->setItem(row,3,new QTableWidgetItem(each.second.first));
    }

    ui->github_tags->sortByColumn(0,Qt::AscendingOrder);
    ui->github_tags->setSortingEnabled(true);
    ui->github_tags->resizeRowsToContents();
    ui->github_tags->resizeColumnToContents(0);
    ui->github_tags->resizeColumnToContents(1);
    ui->github_tags->resizeColumnToContents(2);

    if(!cur_tag.isEmpty())
    {
        for(int row = 0;row < ui->github_tags->rowCount();++row)
            if(ui->github_tags->item(row,0)->text() == cur_tag)
                return ui->github_tags->setCurrentCell(row,0);
        if(!dates[key].isEmpty())
            cur_tag.clear();
    }
}


void FiberDataHub::on_load_tags_clicked()
{
    if(ui->github_repo->currentIndex() < 0 || !fetch_github)
        return;
    const auto& src = current_source();
    QString repo = ui->github_repo->currentData().toString();
    QString key = cache_key(repo);
    bool is_restricted = repo.contains("restricted");
    notes.clear();
    assets.clear();
    ui->github_tags->setRowCount(0);
    if(src.type == "flat_http" && is_restricted)
        return ui->tag_date->setText("Not on "+src.name);

    ui->github_tags->setSortingEnabled(false);
    ui->tag_date->setText("Loading...");
    ui->load_tags->setEnabled(false);
    if(src.type == "flat_http")
    {
        QString url = src.base+"/"+repo+"/index.json";
        tipl::out() << "loading " << url.toStdString();
        return get_first({url},[this,key](QByteArray data,QString err)
        {
            auto root = err.isEmpty() ? QJsonDocument::fromJson(data).object() : QJsonObject();
            finish_catalog(key,root.value("tags").toArray(),root.value("date").toString(),err);
        },[](const QByteArray& d){return QJsonDocument::fromJson(d).object().value("tags").isArray();});
    }
    if(src.type == "github_releases")
    {
        QString url = src.base+"/repos/"+repo+"/releases";
        static const int per_page[] = {64,32,16,8,4};
        int page_size = per_page[std::clamp(github_api_rate_limit/15,0,4)];
        return QTimer::singleShot(0,this,[this,url,key,is_restricted,page_size](){loadTags(QUrl(url),key,is_restricted,QJsonArray(),page_size);});
    }
    finish_catalog(key,{},{},"Unsupported Fiber Data Hub source: "+src.type);
}

QString showQNetworkReplyError(QNetworkReply* reply)
{
    int http_error = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    if(http_error)
        return QMap<int, QString>({
            {301, "Moved Permanently - The requested resource has been permanently moved to a new location."},
            {302, "Found - The requested resource resides temporarily under a different URI."},
            {304, "Not Modified - The server has fulfilled the request, but the document has not been modified."},
            {400, "Bad Request - The request was invalid."},
            {401, "Unauthorized - Valid authentication credentials are required."},
            {404, "Permission Needed - The resource requires access permission."},
            {405, "Method Not Allowed - The request method is not supported for the requested resource."},
            {408, "Request Timeout - The server timed out waiting for the request."},
            {500, "Internal Server Error - The server encountered an unexpected condition."},
            {502, "Bad Gateway - The server received an invalid response from an upstream server."},
            {503, "Service Unavailable - The server is currently unable to handle the request."},
            {504, "Gateway Timeout - The server did not receive a timely response from an upstream server."},
                                      }).value(http_error,"error code: " + QString::number(http_error));

    return reply->errorString();
}

void FiberDataHub::update_rate_limit(QSharedPointer<QNetworkReply> reply)
{
    if(reply->rawHeader("X-RateLimit-Remaining").toInt() == 0)
        return;
    tipl::out() << "api rate limit: " << (github_api_rate_limit = reply->rawHeader("X-RateLimit-Remaining").toInt());
}
void FiberDataHub::loadTags(QUrl url,QString key,bool is_restricted,QJsonArray array,int per_page)
{
    static int retryCount = 0;
    {
        QUrlQuery q(url.query());
        q.removeAllQueryItems("per_page");
        q.addQueryItem("per_page",is_restricted ? "64" : QString::number(per_page));
        url.setQuery(q);
    }

    tags[key] = array;
    if(!array.isEmpty() && key == cache_key(ui->github_repo->currentData().toString()))
        QTimer::singleShot(0,this,[this](){on_github_repo_currentIndexChanged(0);});

    tipl::out() << "loading " << url.toString().toStdString();
    auto reply = main_window.get(url);
    QTimer::singleShot(30000,reply.get(),&QNetworkReply::abort);
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply,url,key,is_restricted,array,per_page]() mutable
    {
        if(reply->error() != QNetworkReply::NoError)
        {
            int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
            if(status != 401 && status != 404 && status != 403 && retryCount < 5)
            {
                reply.reset();
                return QTimer::singleShot((2 << retryCount)*1000,this,[this,url,key,is_restricted,array,per_page]()
                {
                    ++retryCount;
                    loadTags(url,key,is_restricted,array,per_page);
                });
            }
            QString err = reply->error() == QNetworkReply::OperationCanceledError ?
                          QString("Network timeout") : showQNetworkReplyError(reply.get());
            reply.reset();
            return finish_catalog(key,{},{},err);
        }

        auto doc = QJsonDocument::fromJson(reply->readAll());
        if(!doc.isArray())
        {
            reply.reset();
            return finish_catalog(key,{},{},"Invalid response format");
        }
        update_rate_limit(reply);
        retryCount = 0;
        for(const auto& release : doc.array())
            array.append(release);

        static const QRegularExpression next_re("<([^>]+)>; rel=\"next\"");
        auto m = next_re.match(reply->rawHeader("Link"));
        reply.reset();
        if(QUrl nextPg(m.captured(1));m.hasMatch() && nextPg.isValid())
        {
            int delay = github_api_rate_limit < 20 ? 5000 : github_api_rate_limit < 40 ? 1000 : 0;
            return QTimer::singleShot(delay,this,[this,nextPg,key,is_restricted,array,per_page]()
            {
                loadTags(nextPg,key,is_restricted,array,per_page);
            });
        }
        finish_catalog(key,array,{},{});
    });
}


void FiberDataHub::loadFiles()
{
    bool is_restricted = ui->github_repo->currentData().toString().contains("restricted");
    ui->github_release_files->setSortingEnabled(false);
    ui->github_release_files->setUpdatesEnabled(false);
    ui->github_release_files->setRowCount(0);


    for(int tab = ui->github_release_note->count()-1;tab > 0;--tab)
        ui->github_release_note->removeTab(tab);
    github_tsv_link.resize(1);

    QStringList units = {" b", " kb", " mb", " gb"};
    foreach (const QJsonValue& asset,assets[cur_tag])
    {
        QJsonObject assetObject = asset.toObject();
        QString link = asset_url(assetObject,is_restricted);
        if(link.isEmpty())
            continue;
        size_t size = assetObject.value("size").toInteger();
        int i = 0;
        while (size >= 1024 && i < units.size() - 1)
        {
            size /= 1024;
            i++;
        }
        int row = ui->github_release_files->rowCount();
        auto file_name = assetObject.value("name").toString();
        ui->github_release_files->insertRow(row);
        ui->github_release_files->setItem(row, 0, new QTableWidgetItem(file_name));
        ui->github_release_files->setItem(row, 1, new QTableWidgetItem(QString::number(size)+units[i]));
        ui->github_release_files->setItem(row, 2, new QTableWidgetItem(assetObject.value("created_at").toString()));
        ui->github_release_files->setItem(row, 3, new QTableWidgetItem(QString::number(assetObject.value("download_count").toInteger())));
        ui->github_release_files->setItem(row, 4, new QTableWidgetItem(link));
        ui->github_release_files->item(row,1)->setData(Qt::UserRole, assetObject.value("size").toInteger()); // Save the original size
        if(file_name.contains(".tsv"))
        {
            ui->github_release_note->addTab(new QWidget(ui->github_release_note),file_name.remove(".tsv"));
            github_tsv_link.push_back(link);
        }
    }
    downloads.on_progress(QString());
    ui->github_release_files->sortByColumn(0,Qt::AscendingOrder);
    ui->github_release_files->setUpdatesEnabled(true);
    ui->github_release_files->resizeColumnToContents(0);
    ui->github_release_files->resizeColumnToContents(1);
    ui->github_release_files->resizeColumnToContents(2);
    ui->github_release_files->setColumnWidth(3,50);
    ui->github_release_files->setSortingEnabled(true);

    ui->file_count->setText(QString("%1 files").arg(ui->github_release_files->rowCount()));

}


void FiberDataHub::on_github_release_note_currentChanged(int index)
{
    if(index && index < github_tsv_link.size())
    {

        if(!github_tsv_link[index].isEmpty())
        {
            tipl::out() << "downloading " << github_tsv_link[index].toStdString().c_str();
            auto reply = main_window.get(github_tsv_link[index]);
            QEventLoop loop;
            QObject::connect(reply.get(), &QNetworkReply::finished, this, [&loop, this, reply, index]()
            {
                loop.quit();
                if (reply->error() == QNetworkReply::NoError &&
                    index < github_tsv_link.size() &&
                    !github_tsv_link[index].isEmpty())
                {
                    github_tsv_link[index].clear();
                    auto tableWidget = new QTableWidget(ui->github_release_note->widget(index));
                    auto layout = new QVBoxLayout(ui->github_release_note->widget(index));
                    layout->addWidget(tableWidget);

                    QString data = reply->readAll();
                    QStringList rows = data.split("\n");
                    while(rows.count() && rows.back().isEmpty())
                        rows.pop_back();
                    QStringList headers = rows.takeFirst().split("\t");
                    tableWidget->setRowCount(rows.size());
                    tableWidget->setColumnCount(headers.size());
                    tableWidget->setHorizontalHeaderLabels(headers);

                    for (int i = 0; i < rows.size(); ++i) {
                        QStringList cols = rows.at(i).split("\t");
                        for (int j = 0; j < cols.size(); ++j) {
                            QTableWidgetItem* item = new QTableWidgetItem;
                            bool ok;
                            double val = cols.at(j).toDouble(&ok);
                            if (ok)
                                item->setData(Qt::DisplayRole, val);
                            else
                                item->setText(cols.at(j));
                            tableWidget->setItem(i, j, item);
                        }
                    }
                    tableWidget->setSortingEnabled(true);
                }
            });
            loop.exec();

        }
    }
}


void FiberDataHub::on_github_tags_itemSelectionChanged()
{
    if(ui->github_tags->currentRow() >= 0 && ui->github_tags->rowCount())
    {
        cur_tag = ui->github_tags->item(ui->github_tags->currentRow(), 0)->text();
        QString title = ui->github_tags->item(ui->github_tags->currentRow(), 3)->text();
        ui->github_repo_title->setText(title);
        auto content = notes[cur_tag].split('\n');
        if(!content.empty() && content[0].contains(title))
            content.remove(0);
        ui->github_note->setMarkdown(content.join('\n'));
        ui->github_release_note->setCurrentIndex(0);
        loadFiles();
    }
    ui->github_tags->setColumnWidth(3,50);
}

void FiberDataHub::on_browseDownloadDir_clicked()
{
    QString filename =
        QFileDialog::getExistingDirectory(this,"Browse Download Directory",
                                          ui->download_dir->text());
    if ( filename.isEmpty() )
        return;
    ui->download_dir->setText(filename);
}


void FiberDataHub::on_github_release_files_itemSelectionChanged()
{
    int selectedRows = ui->github_release_files->selectionModel()->selectedRows().size();
    bool downloading = downloads.busy(ui->github_repo->currentData().toString());
    ui->github_release_files->setColumnWidth(3,50);
    ui->github_download->setEnabled(downloading || selectedRows > 0);
    if(selectedRows == 1 && ui->github_release_files->currentRow() >= 0)
    {
        auto file_name = ui->github_release_files->item(ui->github_release_files->currentRow(),0)->text();
        ui->github_open_file->setText(QString("Open %1").arg(file_name));
        ui->github_open_file->setVisible(true);
        ui->github_open_file_mode->setVisible(true);
        ui->github_open_file_mode->clear();
        ui->github_open_file_mode->addItem("O1: View Image");
        ui->github_open_file_mode->addItem(file_name.endsWith(".src.gz") || file_name.endsWith(".sz") ? "T2: Reconstruction": "T3: Fiber Tracking");
        ui->github_open_file_mode->setCurrentIndex(file_name.endsWith(".nii.gz") || file_name.endsWith(".nii") ? 0 : 1 );
        if(file_name.endsWith(".db.fz") || file_name.endsWith(".db.fib.gz") || file_name.endsWith(".dz"))
        {
            ui->github_open_file_mode->addItems({"C2: View Database","C3: Correlational Tracking"});
            ui->github_open_file_mode->setCurrentIndex(2);
        }
    }
    else
    {
        ui->github_open_file->setVisible(false);
        ui->github_open_file_mode->setVisible(false);
    }
    ui->github_download->setText(downloading ? QString("Cancel") :
                                 selectedRows > 0 ? QString("Download %1 File(s)...").arg(selectedRows) : QString("Download"));
    ui->file_count->setText(QString("%1/%2 files").arg(selectedRows).arg(ui->github_release_files->rowCount()));
}


void FiberDataHub::on_github_select_all_clicked()
{
    ui->github_release_files->selectAll();
}


void FiberDataHub::on_github_download_clicked()
{
    QString repo = ui->github_repo->currentData().toString();
    if(downloads.busy(repo))
        return downloads.cancel(repo);
    downloads.clear_finished();
    download_selected();
}

void FiberDataHub::download_selected(void)
{
    QString repo = ui->github_repo->currentData().toString();
    for(const auto& index : ui->github_release_files->selectionModel()->selectedRows())
        downloads.add(repo,ui->github_release_files->item(index.row(),4)->text(),
                      ui->download_dir->text() + "/" + ui->github_release_files->item(index.row(),0)->text(),ui->download_overwrite->isChecked());
    ui->github_release_files->clearSelection(); // the selection color would hide the progress bars
    downloads.next();
}


void FiberDataHub::on_github_select_matching_clicked()
{
    tipl::progress p("select matching");
    QString pattern = QInputDialog::getText(this, "Select Matching", "Enter a sub text (fib.gz), wild card (*.fib.gz) or regex pattern:");
    if (pattern.isEmpty())
        return;
    Qt::MatchFlag flags = Qt::MatchContains;
    if(pattern.contains("*"))
        flags = Qt::MatchWildcard;
    else
    if(pattern.contains(QRegularExpression("[.^$|()\\[\\]{}*+?\\\\]")))
    {
        QRegularExpression regex(pattern);
        if (regex.isValid())
            flags = Qt::MatchRegularExpression;
        else
        {
            QMessageBox::critical(this,"ERROR","Invalid regular expression pattern");
            return;
        }
    }
    QList<QTableWidgetItem*> items = ui->github_release_files->findItems(pattern, flags);
    ui->github_release_files->blockSignals(true);
    ui->github_release_files->clearSelection();
    for (int i = 0; p(i, items.size()); ++i)
        ui->github_release_files->setRangeSelected(QTableWidgetSelectionRange(items[i]->row(), 0, items[i]->row(), ui->github_release_files->columnCount() - 1), true);
    ui->github_release_files->blockSignals(false);
    on_github_release_files_itemSelectionChanged();
}





void FiberDataHub::on_github_open_file_clicked()
{
    auto row = ui->github_release_files->currentRow();
    if(row < 0)
        return;
    QDir dir(QStandardPaths::writableLocation(QStandardPaths::TempLocation) + "/" + cur_tag);
    if (!dir.exists() && !dir.mkpath("."))
        return QMessageBox::critical(this,"ERROR","cannot create a temporary directory to store file"),void();

    QString filePath = dir.path()+ "/" + ui->github_release_files->item(row, 0)->text();
    auto git_open = [this,filePath,mode = ui->github_open_file_mode->currentIndex()](void) // mode now: a deferred open must not see a later selection
    {
        if(filePath.endsWith(".nii.gz") || filePath.endsWith(".nii") ||
           filePath.endsWith(".fib.gz") || filePath.endsWith(".fz") || filePath.endsWith(".dz"))
        {

            if(mode == 0)
                main_window.loadNii(QStringList() << filePath);
            else
            if(mode == 1)
                main_window.loadFib(filePath);
            else
            if(mode > 1) // open db
            {
                auto database = std::make_shared<group_connectometry_analysis>();
                tipl::progress prog("reading connectometry db");
                if(!database->load_database(filePath.toStdString().c_str()))
                {
                    QMessageBox::critical(this,"ERROR",database->error_msg.c_str());
                    return;
                }
                if(mode == 2)
                {
                    auto db = new db_window(&main_window,database);
                    db->setWindowTitle(filePath);
                    db->setAttribute(Qt::WA_DeleteOnClose);
                    db->show();
                }
                else
                {
                    auto group_cnt = new group_connectometry(&main_window,database,filePath);
                    group_cnt->setWindowTitle(filePath);
                    group_cnt->setAttribute(Qt::WA_DeleteOnClose);
                    group_cnt->show();
                }
            }
        }
        else
        {
            if(mode == 0)
                main_window.loadNii(QStringList() << filePath);
            else
                main_window.openFile(QStringList() << filePath);
        }
    };


    qint64 bytesTotal = ui->github_release_files->item(row, 1)->data(Qt::UserRole).toLongLong();
    if (QFile::exists(filePath) && !ui->download_overwrite->isChecked())
    {
        git_open();
        return;
    }
    tipl::out() << "download file to " << filePath.toStdString();
    QProgressDialog progressDialog("Downloading...", "Cancel", 0, 100, this);
    progressDialog.setModal(true);
    progressDialog.show();
    auto reply = main_window.get(ui->github_release_files->item(row, 4)->text());
    QObject::connect(&progressDialog,&QProgressDialog::canceled,reply.get(),&QNetworkReply::abort);
    QEventLoop loop;
    QString error;
    bool done = false;
    download_to_file(reply.get(),filePath,[&](qint64 received,qint64 total)
    {
        if(total <= 0)
            total = bytesTotal;
        if(total > 0)
            progressDialog.setValue(int(received*100/total));
    },[&](bool ok,QString e){done = ok,error = e;loop.quit();});
    if(!reply->isFinished()) // already finished if the file could not be opened
        loop.exec();
    progressDialog.close();
    if(done)
        QTimer::singleShot(0, this, [git_open](){git_open();});
    else if(!error.isEmpty())
        QMessageBox::critical(this, "ERROR", error);
}
