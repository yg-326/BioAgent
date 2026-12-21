"""Native R installer preflight and version facts, shared by existing backends.

This module is an installer recipe, not a package manager. BiocManager and R's
install.packages/tools continue to own dependency installation and resolution.
"""
import re
from capability_types import DependencyPreparationBlocked

BIOC_R = {'3.15':'4.2','3.16':'4.2','3.17':'4.3','3.18':'4.3',
          '3.19':'4.4','3.20':'4.4','3.21':'4.5','3.22':'4.5','3.23':'4.6'}
BIOC_316 = {'DESeq2':'1.38.3','clusterProfiler':'4.6.2','enrichplot':'1.18.4','org.Hs.eg.db':'3.16.0'}


def validate_runtime(runtime, policy, requirements=()):
    match = re.search(r'(\d+\.\d+\.\d+)', runtime.get('r', ''))
    if not match:
        raise DependencyPreparationBlocked('BIOAGENT_ERROR r_runtime_unverified: no actual R version')
    actual = match[1]
    expected = policy.required_r_version
    bio = policy.bioconductor_version
    if expected and actual != expected:
        raise DependencyPreparationBlocked(f'BIOAGENT_ERROR version_conflict R requested={expected} actual={actual}')
    if bio and BIOC_R.get(bio) != '.'.join(actual.split('.')[:2]):
        raise DependencyPreparationBlocked(f'BIOAGENT_ERROR r_bioconductor_incompatible R={actual} Bioconductor={bio}')
    installed=runtime.get('bioconductor_installed')
    if bio and installed and '.'.join(installed.split('.')[:2]) != bio:
        raise DependencyPreparationBlocked(f'BIOAGENT_ERROR version_conflict Bioconductor requested={bio} installed={installed}')
    if bio == '3.16':
        for requirement in requirements:
            if requirement.ecosystem=='r' and requirement.name in BIOC_316 and requirement.version not in (None,BIOC_316[requirement.name]):
                raise DependencyPreparationBlocked(f'BIOAGENT_ERROR version_conflict {requirement.name} requested={requirement.version} Bioconductor 3.16 provides={BIOC_316[requirement.name]}')
    return {'r':actual, 'bioconductor_target':bio, 'bioconductor_installed':runtime.get('bioconductor_installed')}


R_BUILD_PREFLIGHT = r'''
verified_build_tools <- character()
check_build_tools <- function(packages, system_requirements=character()) {
  if(.Platform$OS.type=="windows" || !length(packages)) return(invisible(NULL))
  fail <- function(kind, note) stop(paste("BIOAGENT_ERROR",kind,note),call.=FALSE)
  fortran <- any(grepl("\\bFortran\\b",system_requirements,ignore.case=TRUE),na.rm=TRUE)
  commands <- c("make","gcc","g++",if(fortran) "gfortran")
  if(all(commands %in% verified_build_tools)) return(invisible(NULL))
  missing <- commands[!nzchar(Sys.which(commands))]
  if(length(missing)) fail("system_dependency_missing",paste(paste(missing,collapse=","),"needed by",
    paste(packages,collapse=","),"; select a verified system preparation receipt"))
  root <- tempfile("r-toolchain-"); dir.create(root)
  previous <- setwd(root)
  on.exit({setwd(previous);unlink(root,recursive=TRUE)},add=TRUE)
  writeLines(c("#include <R.h>", "void bioagent_c(void) {}"),"probe_c.c")
  writeLines(c("#include <R.h>", "#include <vector>", "void bioagent_cpp() { std::vector<int> x; }"),"probe_cpp.cpp")
  sources <- c("probe_c.c","probe_cpp.cpp")
  if(fortran) {
    writeLines(c("      subroutine bioagent_fortran()", "      end"),"probe_f.f")
    sources <- c(sources,"probe_f.f")
  }
  output <- suppressWarnings(system2(file.path(R.home("bin"),"R"),
    c("CMD","SHLIB","-o","probe.so",sources),stdout=TRUE,stderr=TRUE,timeout=45))
  status <- attr(output,"status")
  if(identical(status,124L)) fail("build_preflight_timeout","R compiler/linker probe exceeded 45 seconds")
  if(!is.null(status) || !file.exists("probe.so")) fail("system_dependency_missing",
    paste("R compiler/linker or development headers unavailable:",paste(tail(output,8),collapse=" ")))
  verified_build_tools <<- union(verified_build_tools, commands)
}
'''


R_INSTALL = R_BUILD_PREFLIGHT + r'''a <- commandArgs(TRUE); lib <- a[1]
cran_mirrors <- strsplit(a[2], "|", fixed=TRUE)[[1]]; repo <- cran_mirrors[1]
download_timeout <- if (a[3] == "unlimited") .Machine$integer.max else as.integer(a[3])
index_timeout <- if (a[4] == "unlimited") .Machine$integer.max else as.integer(a[4])
attempts <- as.integer(a[5]); mirrors <- strsplit(a[6], "|", fixed=TRUE)[[1]]
specs <- a[-seq_len(6)]
option <- function(prefix) { v <- specs[startsWith(specs,prefix)]; if(length(v)) substring(v[1],nchar(prefix)+1) else "" }
bio <- option("--bioconductor="); required_r <- option("--r-version="); sha_python <- option("--sha-python=")
preflight_only <- "--preflight-only" %in% specs
prefer_installed <- preflight_only && "--prefer-installed" %in% specs
retain_installed <- prefer_installed && "--retain-installed" %in% specs
constraint_file <- option("--constraints=")
hard_constraints <- if(nzchar(constraint_file)) jsonlite::fromJSON(constraint_file,simplifyVector=FALSE) else list()
constraint_ok <- function(n,v) {
 for(row in hard_constraints) if(row$name==n) for(term in row$terms) {
  cmp<-compareVersion(v,term$version)
  if(!switch(term$op,'>='=cmp>=0,'>'=cmp>0,'<='=cmp<=0,'<'=cmp<0,'=='=cmp==0,'!='=cmp!=0,FALSE)) return(FALSE)
 }
 TRUE
}
specs <- specs[!startsWith(specs,"--")]
parts <- strsplit(specs,"@",fixed=TRUE); packages <- vapply(parts,`[`,character(1),1)
pins <- setNames(vapply(parts,function(x) if(length(x)>1) x[2] else "",character(1)),packages)
.libPaths(c(lib,.libPaths())); options(repos=c(CRAN=repo), Ncpus=1, timeout=index_timeout)
if(retain_installed) {
 ip<-installed.packages();ip<-ip[!duplicated(ip[,'Package']),,drop=FALSE]
 extra<-setdiff(ip[,'Package'],packages);packages<-c(packages,extra)
 pins<-c(pins,setNames(rep('',length(extra)),extra))
}
for(row in hard_constraints) for(term in row$terms) if(term$op=='==') {
 if(!(row$name %in% packages)) {packages<-c(packages,row$name);pins<-c(pins,setNames('',row$name))}
 pins[[row$name]]<-term$version
}
fail <- function(kind, note) stop(paste("BIOAGENT_ERROR",kind,note),call.=FALSE)
emit <- function(stage, package="", repository="", note="") {
  cat("BIOAGENT_DEPENDENCY", stage, package, repository, gsub("[\t\r\n]"," ",note), sep="\t")
  cat("\n"); flush(stdout())
}
.bioagent_transfer <- function(stage, urls, files) {
  for(i in seq_along(files)) cat(paste(c("BIOAGENT_TRANSFER",stage,as.character(files[i]),as.character(urls[i])),collapse="\t"),"\n",sep="")
  flush(stdout())
}
suppressMessages(trace("download.file",where=asNamespace("utils"),print=FALSE,
  tracer=quote(get(".bioagent_transfer",envir=.GlobalEnv)("start",url,destfile)),
  exit=quote(get(".bioagent_transfer",envir=.GlobalEnv)("end",url,destfile))))
rminor <- paste(R.version$major,strsplit(R.version$minor,".",fixed=TRUE)[[1]][1],sep=".")
mapping <- c("3.15"="4.2","3.16"="4.2","3.17"="4.3","3.18"="4.3","3.19"="4.4","3.20"="4.4","3.21"="4.5","3.22"="4.5","3.23"="4.6")
if(nzchar(required_r) && as.character(getRversion())!=required_r) fail("version_conflict",paste("R requested",required_r,"actual",getRversion()))
if(!nzchar(bio)) {
  if(requireNamespace("BiocManager",quietly=TRUE)) bio <- as.character(BiocManager::version())
  else { compatible <- names(mapping)[mapping==rminor]; if(length(compatible)) bio <- tail(compatible,1) }
}
if(nzchar(bio) && (!(bio %in% names(mapping)) || mapping[[bio]]!=rminor)) fail("r_bioconductor_incompatible",paste("R",rminor,"Bioconductor",bio))
usable <- function(n) {
  # Earlier package probes must not keep an old dependency namespace loaded
  # after install.packages updates that dependency on disk.
  probe <- tempfile("load-check-",fileext=".R")
  on.exit(unlink(probe),add=TRUE)
  writeLines(c('a<-commandArgs(TRUE); .libPaths(c(a[1],.libPaths()))',
    'tryCatch({loadNamespace(a[2]); invisible(NULL)},error=function(e) {message(conditionMessage(e)); quit(status=1)})'),probe)
  output <- system2(file.path(R.home("bin"),"Rscript"),
    c("--vanilla",shQuote(probe),shQuote(lib),shQuote(n)),stdout=TRUE,stderr=TRUE)
  status <- attr(output,"status")
  ok <- is.null(status) || status==0L
  if(!ok) emit("load_failed",n,"",paste(output,collapse=" "))
  ok
}
read_cran <- function(mirror) {
  emit("repository","",mirror,"Reading CRAN index")
  metadata <- tryCatch(available.packages(repos=mirror,filters=list()),error=function(e) {message(conditionMessage(e));NULL})
  if(!is.matrix(metadata) || !nrow(metadata)) return(NULL)
  metadata
}
cran <- NULL
for(mirror in cran_mirrors) {
  cran <- read_cran(mirror)
  if(!is.null(cran)) {repo <- mirror;break}
  emit("retrying","",mirror,"CRAN index unavailable")
}
if(is.null(cran)) fail("source_unavailable","No configured CRAN repository has an available package index")
field <- function(db,n,k,default="") if(k %in% colnames(db)) as.character(db[n,k]) else default
catalog <- cran; sources <- setNames(rep(repo,nrow(cran)),rownames(cran))
archives <- list(); archive_receipts <- list()
# Deliberately narrow Archive scope: only the two CRAN members of the G04 group.
archive_allowed <- c("ggplot2", "pheatmap")
archive_hashes <- c("ggplot2@3.4.4"="2d76ec065d3e604d019506f45b3b713ae20f38e47dbebfb5ba1648b47fe63e46",
  "MASS@7.3-60.0.1"="74df93593029b803d78902c95eddcaa2e7e9ed186ab0be40b56f3f8bfd13adbd",
  "Matrix@1.6-5"="726c8d46626e73d1d6e76a74679813c6df96ffdee1aee45d94e7014cb4ceb97d",
  "mgcv@1.9-1"="700fbc37bedd3a49505b9bc4949faee156d9cfb4f669d797d06a10a15a5bdb32",
  "ggnewscale@0.4.10"="9fd61539674d056c7b18d6d6014604ba534c710bcd8c05c77590368845280dc9",
  "ggraph@2.1.0"="686fdb22dc4f613273fb755ec42399a208b4d10348eecd1a217afd4612245c1f",
  "cowplot@1.1.3"="8756971af5c50381cf00ec7ed622fd5cf3d70f534bdfa3ebadd157b5aef5b273",
  "ggforce@0.4.2"="c145b0e6ed6847d409ed2fe103b81234855bc0661cde2bfb4410fb23680e51a8",
  "ggrepel@0.9.5"="d1e600e56c2ad345961ed23f30f04b81c631ff94bd6762a260c62e0206cf8caa",
  "shadowtext@0.1.2"="253c4e737dbb302aa0729e5074e84cbfde2a73bfd7a0fd2c74b557cb728bae7d",
  "patchwork@1.1.3"="e976424f4bd88e075f2ca6836db2aa1eb5fa7ad6a20ad0a34a4d5047d59ad71e",
  "BH@1.78.0-0"="3b9e9d07682013e0c06a396dda176b405eab99a7273eca6c40d1b4c4110e8cb3",
  "tidytree@0.4.6"="dba909ba767283fa76795a67e048ff1c8cd339c7e44f64c9698c70ecb3d92292",
  "matrixStats@0.63.0"="c000b60421742eb035ff4ceedd3e588a79e4b28985484f0c81361e5a6c351f5f")
hash_file <- function(file) {
  if(!nzchar(sha_python)) fail("source_unavailable","SHA256 interpreter not configured")
  code <- "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())"
  out <- system2(sha_python,c("-I","-c",shQuote(code),shQuote(file)),stdout=TRUE)
  if(length(out)!=1 || !grepl("^[a-f0-9]{64}$",out)) fail("source_unavailable","Archive SHA256 unavailable")
  out
}
prepare_archive <- function(n,v) {
    url <- paste0("https://cloud.r-project.org/src/contrib/Archive/",n,"/",n,"_",v,".tar.gz")
    file <- tempfile(fileext=".tar.gz"); download.file(url,file,mode="wb",quiet=FALSE)
    checksum <- hash_file(file)
    expected<-archive_hashes[paste0(n,"@",v)]
    if(length(expected) && !is.na(expected) && checksum!=expected) fail("source_unavailable",paste("Archive SHA256 mismatch",n,v))
    tmp <- tempfile();dir.create(tmp);desc <- paste0(n,"/DESCRIPTION")
    untar(file,files=desc,exdir=tmp);fields <- read.dcf(file.path(tmp,desc))[1,]
    if(fields[["Package"]]!=n || fields[["Version"]]!=v) fail("version_conflict",paste("Archive metadata differs",n))
    row <- setNames(rep(NA_character_,ncol(catalog)),colnames(catalog))
    for(k in intersect(names(fields),names(row))) row[[k]] <- fields[[k]]
    if('Repository' %in% names(row)) row[['Repository']] <- paste0(repo,'/src/contrib')
    if(n %in% rownames(catalog)) catalog[n,] <<- row else catalog <<- rbind(catalog,matrix(row,nrow=1,dimnames=list(n,names(row))))
    sources[[n]] <<- url; archives[[n]] <<- file
    archive_receipts[[n]] <<- list(url=url,sha256=checksum,version=v)
    unlink(tmp,recursive=TRUE)
}
installed_for_pins<-installed.packages();installed_for_pins<-installed_for_pins[!duplicated(installed_for_pins[,'Package']),,drop=FALSE]
for(n in intersect(packages,rownames(cran))) {
  if(prefer_installed && n %in% rownames(installed_for_pins) && nzchar(pins[[n]]) &&
      pins[[n]]==installed_for_pins[n,'Version']) next
  if(nzchar(pins[[n]]) && (!(n %in% rownames(cran)) || field(cran,n,"Version")!=pins[[n]])) prepare_archive(n,pins[[n]])
}

repository_rows<-list();repository_sources<-list()
prefer_inventory <- function() {
  if(!prefer_installed) return(invisible(NULL))
  ip<-installed.packages();ip<-ip[!duplicated(ip[,'Package']),,drop=FALSE]
  for(n in rownames(ip)) {
    if(n %in% packages && nzchar(pins[[n]]) && pins[[n]]!=ip[n,'Version'])next
    if(!constraint_ok(n,ip[n,'Version']))next
    if(n %in% rownames(catalog) && sources[[n]]!='installed-template') {
      repository_rows[[n]]<<-catalog[n,];repository_sources[[n]]<<-sources[[n]]
    }
    desc<-read.dcf(file.path(ip[n,'LibPath'],n,'DESCRIPTION'))[1,]
    row<-setNames(rep(NA_character_,ncol(catalog)),colnames(catalog))
    for(k in intersect(names(desc),names(row)))row[[k]]<-desc[[k]]
    if(n %in% rownames(catalog))catalog[n,]<<-row else catalog<<-rbind(catalog,matrix(row,nrow=1,dimnames=list(n,names(row))))
    sources[[n]]<<-'installed-template'
  }
}
prefer_inventory()
remaining <- setdiff(packages,rownames(catalog))
if(prefer_installed) {
  preliminary<-unique(c(packages,unlist(tools::package_dependencies(packages,catalog,
    which=c('Depends','Imports','LinkingTo'),recursive=TRUE))))
  remaining<-union(remaining,setdiff(preliminary,c('R',rownames(catalog))))
}
bioc_names <- character();bioc_repos <- character()
if(length(remaining)) {
  if(!nzchar(bio)) fail("r_bioconductor_incompatible",paste("No approved Bioconductor version for R",rminor))
  # Both software and annotation indexes are required before judging a BioC name absent.
  for(mirror in mirrors) {
    indexes <- list(); index_paths <- character(); ok <- TRUE
    for(section in c("bioc","data/annotation")) {
      base <- paste0(mirror,"/packages/",bio,"/",section)
      suffix <- if(.Platform$OS.type=="windows" && section=="bioc") paste0("bin/windows/contrib/",rminor) else "src/contrib"
      index <- paste0(base,"/",suffix,"/PACKAGES.rds");emit("repository","",index,"Reading Bioconductor index")
      meta <- tryCatch({f<-tempfile();download.file(index,f,mode="wb",quiet=TRUE,method="libcurl");x<-readRDS(f);unlink(f);x},error=function(e) {message(conditionMessage(e));NULL})
      if(!is.matrix(meta) || !nrow(meta)) {ok<-FALSE;break}
      indexes[[base]] <- meta
      index_paths[[base]] <- paste0(base,'/',suffix)
    }
    if(ok) {bioc_repos<-names(indexes);break}
    emit("retrying","",mirror,"Bioconductor index unavailable")
  }
  if(!length(bioc_repos)) fail("source_unavailable","Bioconductor software/annotation indexes could not be validated")
  for(base in names(indexes)) {
    db<-indexes[[base]]; bioc_names<-union(bioc_names,rownames(db))
    if(!('Repository' %in% colnames(db))) db<-cbind(db,Repository=rep(index_paths[[base]],nrow(db))) else db[,'Repository']<-index_paths[[base]]
    columns<-union(colnames(catalog),colnames(db))
    expand<-function(x) {out<-matrix(NA_character_,nrow(x),length(columns),dimnames=list(rownames(x),columns));out[,colnames(x)]<-x;out}
    fresh<-setdiff(rownames(db),rownames(catalog));catalog<-rbind(expand(catalog),expand(db[fresh,,drop=FALSE]))
    sources[fresh]<-base
  }
}
prefer_inventory()
for(n in packages) {
  if(!(n %in% rownames(catalog))) fail("package_unavailable",paste(n,"absent from validated CRAN/Bioconductor indexes"))
  if(nzchar(pins[[n]]) && field(catalog,n,"Version")!=pins[[n]]) fail("version_conflict",paste(n,"requested",pins[[n]],"available",field(catalog,n,"Version"),"Bioconductor",bio))
}
for(k in setdiff(c("Depends","Imports","LinkingTo"),colnames(catalog))) {
  catalog<-cbind(catalog,rep(NA_character_,nrow(catalog)));colnames(catalog)[ncol(catalog)]<-k
}
deps <- unique(c(packages,unlist(tools::package_dependencies(packages,catalog,which=c("Depends","Imports","LinkingTo"),recursive=TRUE))))
# Reuse installed packages only while they meet the current dependency edges.
# An insufficient installed version yields to the existing repository candidate;
# tools::package_dependencies and the original checks still own resolution.
if(prefer_installed) for(pass in seq_len(length(repository_rows)+1L)) {
  changed<-FALSE
  for(n in intersect(deps,rownames(catalog))) for(k in c('Depends','Imports','LinkingTo')) {
    values<-field(catalog,n,k);if(is.na(values))next
    for(value in strsplit(values,',',fixed=TRUE)[[1]]) {
      m<-regmatches(trimws(value),regexec('^([[:alnum:].]+)[[:space:]]*\\(([><=]+)[[:space:]]*([^)]*)\\)$',trimws(value),perl=TRUE))[[1]]
      if(length(m)!=4)next
      parent<-m[2]
      if(is.null(repository_rows[[parent]]) || sources[[parent]]!='installed-template')next
      if(parent %in% packages && nzchar(pins[[parent]]))next
      cmp<-compareVersion(field(catalog,parent,'Version'),trimws(m[4]))
      valid<-switch(m[3],'>='=cmp>=0,'>'=cmp>0,'<='=cmp<=0,'<'=cmp<0,'=='=cmp==0,'='=cmp==0,FALSE)
      if(!valid) {
        old<-repository_rows[[parent]];row<-setNames(rep(NA_character_,ncol(catalog)),colnames(catalog))
        row[intersect(names(old),names(row))]<-old[intersect(names(old),names(row))]
        catalog[parent,]<-row;sources[[parent]]<-repository_sources[[parent]];changed<-TRUE
      }
    }
  }
  if(!changed)break
  deps<-unique(c(packages,unlist(tools::package_dependencies(packages,catalog,which=c('Depends','Imports','LinkingTo'),recursive=TRUE))))
}
# These Bioconductor 3.16 packages rely on older compiler and namespace APIs.
# Keep explicit user pins and validate the resulting dependency edges below.
if(rminor=='4.2' && bio=='3.16') {
  compatible<-character()
  if('fgsea' %in% deps) compatible<-c(compatible,BH='1.78.0-0')
  if('treeio' %in% deps || 'ggtree' %in% deps) compatible<-c(compatible,tidytree='0.4.6')
  ggplot_pin<-if('ggplot2' %in% packages) pins[['ggplot2']] else ''
  if('ggtree' %in% deps && !nzchar(ggplot_pin)) {
    compatible<-c(compatible,ggplot2='3.4.4')
    ggplot_pin<-'3.4.4'
  }
  if(ggplot_pin=='3.4.4') {
    compatible<-c(compatible,ggnewscale='0.4.10',ggraph='2.1.0',cowplot='1.1.3',ggforce='0.4.2',
                  ggrepel='0.9.5',shadowtext='0.1.2',patchwork='1.1.3',matrixStats='0.63.0')
  }
  for(n in intersect(deps,names(compatible))) {
    if(n %in% packages && nzchar(pins[[n]])) next
    if(prefer_installed && sources[[n]]=='installed-template') next
    prepare_archive(n,compatible[[n]])
  }
  deps<-unique(c(packages,unlist(tools::package_dependencies(packages,catalog,which=c('Depends','Imports','LinkingTo'),recursive=TRUE))))
}
# Apply the existing R-version fallbacks after the archive choices above.
# In particular, ggplot2 3.4.4 adds mgcv to the dependency graph.
compatibility <- c(MASS="7.3-60.0.1",Matrix="1.6-5",mgcv="1.9-1")
if(rminor=="4.2" && bio=="3.16" && any(packages %in% c(archive_allowed,"DESeq2","clusterProfiler","enrichplot","org.Hs.eg.db"))) {
  for(n in intersect(deps,names(compatibility))) {
    if(n %in% packages && nzchar(pins[[n]])) next
    depends<-field(catalog,n,"Depends")
    if(!is.na(depends) && grepl("R \\(>= 4\\.[4-9]",depends)) prepare_archive(n,compatibility[[n]])
  }
  deps <- unique(c(packages,unlist(tools::package_dependencies(packages,catalog,which=c("Depends","Imports","LinkingTo"),recursive=TRUE))))
}

resolution <- list(r=as.character(getRversion()),bioconductor=bio,requested=as.list(pins),archives=archive_receipts,
  packages=lapply(intersect(deps,rownames(catalog)),function(n) list(name=n,version=field(catalog,n,"Version"),source=sources[[n]],r_dependency=field(catalog,n,"Depends"),imports=field(catalog,n,'Imports'),linking_to=field(catalog,n,'LinkingTo'),
    repository=field(catalog,n,'Repository'),md5=field(catalog,n,'MD5sum'),system_requirements=field(catalog,n,'SystemRequirements'),needs_compilation=field(catalog,n,'NeedsCompilation'))))
writeLines(jsonlite::toJSON(resolution,auto_unbox=TRUE,pretty=TRUE),file.path(dirname(lib),"r-resolution.json"))
emit("resolved",paste(packages,collapse=", "),"",paste("R",getRversion(),"Bioconductor",bio))
installed_preflight<-installed.packages()
base_packages<-rownames(installed_preflight)[!is.na(installed_preflight[,'Priority']) & installed_preflight[,'Priority']=='base']
for(n in intersect(deps,rownames(catalog))) for(dependency_field in c('Depends','Imports','LinkingTo')) {
  dep<-field(catalog,n,dependency_field); if(is.na(dep)) next
  for(value in strsplit(dep,",",fixed=TRUE)[[1]]) {
    value<-trimws(value)
    if(!nzchar(value))next
    match<-regmatches(value,regexec('^([[:alnum:].]+)[[:space:]]*(?:\\(([><=]+)[[:space:]]*([^)]*)\\))?$',value,perl=TRUE))[[1]]
    if(!length(match))fail('version_conflict',paste('Unparsed dependency',n,value))
    parent<-match[2]
    actual<-if(parent=='R')as.character(getRversion()) else if(parent %in% base_packages)installed_preflight[parent,'Version'] else if(parent %in% rownames(catalog))field(catalog,parent,'Version') else NA_character_
    if(is.na(actual))fail('package_unavailable',paste(n,'requires',value,'absent from validated catalog'))
    if(length(match)>=4 && nzchar(match[3])) {
      cmp<-compareVersion(actual,trimws(match[4]));op<-match[3]
      valid<-switch(op,'>='=cmp>=0,'>'=cmp>0,'<='=cmp<=0,'<'=cmp<0,'=='=cmp==0,'='=cmp==0,FALSE)
      if(!valid)fail('version_conflict',paste(n,dependency_field,'requires',value,'resolved',actual))
    }
  }
}
for(row in hard_constraints) {
 if(!(row$name %in% rownames(catalog)) || !constraint_ok(row$name,field(catalog,row$name,'Version')))
  fail('candidate_scope_incomplete',paste('No candidate in installed/current/explicit Archive scope satisfies',row$name,
   '; this does not prove all historical combinations unsatisfiable'))
}
if(preflight_only) quit(status=0)
if(.Platform$OS.type!="windows") {
  compiled<-intersect(deps,rownames(catalog));compiled<-compiled[vapply(compiled,function(n) identical(field(catalog,n,"NeedsCompilation"),"yes"),logical(1))]
  installed<-installed.packages()
  compiled<-compiled[!vapply(compiled,function(n) n %in% rownames(installed) && identical(installed[n,"Version"],field(catalog,n,"Version")),logical(1))]
  emit("build_preflight",paste(compiled,collapse=","),"","Checking resolved R build prerequisites")
  check_build_tools(compiled,vapply(compiled,function(n) field(catalog,n,"SystemRequirements"),character(1)))
}
all_repos<-c(CRAN=repo,if(length(bioc_repos)) setNames(bioc_repos,paste0("BioC",seq_along(bioc_repos))) else character())
options(repos=all_repos,timeout=download_timeout)
archive_done<-character()
install_cran <- function(n) {
  if(n %in% archive_done) return(invisible(TRUE))
  last_error<-""
  for(mirror in c(repo,setdiff(cran_mirrors,repo))) {
    if(mirror!=repo && is.null(read_cran(mirror))) next
    emit("installing",n,mirror,"Preparing CRAN package")
    source_error<-FALSE
    tryCatch({
      if(!is.null(archives[[n]])) {
        archive_deps<-unlist(tools::package_dependencies(n,catalog,which=c("Depends","Imports","LinkingTo"),recursive=TRUE))
        for(parent in intersect(archive_deps,names(archives))) if(!(parent %in% archive_done)) install_cran(parent)
        need<-setdiff(archive_deps,c(names(archives),rownames(installed.packages())))
        if(length(need)) install.packages(need,lib=lib,repos=all_repos,available=catalog)
        install.packages(archives[[n]],lib=lib,repos=NULL,type="source")
      } else install.packages(n,lib=lib,repos=mirror,available=catalog,quiet=FALSE)
    },error=function(e) {
      last_error<<-conditionMessage(e)
      source_error<<-grepl("download|HTTP|TLS|certificate|connection|timed out|cannot open URL",last_error,ignore.case=TRUE)
      message(last_error)
    })
    if(usable(n)) {
      if(!is.null(archive_receipts[[n]])) {
        expected<-archive_receipts[[n]]$version
        raw_version<-as.character(packageDescription(n,fields='Version'))
        if(raw_version!=expected || compareVersion(as.character(packageVersion(n)),expected)!=0)fail('version_conflict',paste('Archive installed version differs',n,'expected',expected,'DESCRIPTION',raw_version))
      }
      archive_done<<-union(archive_done,n); return(invisible(TRUE))
    }
    if(!source_error) fail("installation_failed",paste("CRAN package preparation failed:",n,last_error))
    emit("retrying",n,mirror,last_error)
  }
  fail("source_unavailable",paste(n,last_error))
}
for(n in setdiff(names(archives),packages)) install_cran(n)
for(n in intersect(packages,rownames(cran))) install_cran(n)
for(n in setdiff(names(archives),rownames(cran))) install_cran(n)
remaining<-intersect(packages,bioc_names)
if(length(remaining)) {
  if(!usable("BiocManager")) install_cran("BiocManager")
  # BiocManager's config read may use url()/readLines rather than download.file.
  # Supply the official bytes locally through the existing controlled download bridge.
  config<-file.path(dirname(lib),"bioconductor-config.yaml")
  download.file("https://bioconductor.org/config.yaml",config,mode="wb",quiet=TRUE)
  Sys.setenv(BIOCONDUCTOR_CONFIG_FILE=paste0("file://",normalizePath(config,winslash="/")))
  options(BioC_mirror=sub(paste0("/packages/",bio,"/.*$"),"",bioc_repos[1]))
  emit("installing",paste(remaining,collapse=", "),getOption("BioC_mirror"),paste("Bioconductor",bio))
  # Preserve the already validated, Archive-adapted dependency catalog. The
  # original BiocManager install path passes this public argument to R's installer.
  BiocManager::install(remaining,lib=lib,version=bio,ask=FALSE,update=FALSE,quiet=FALSE,force=TRUE,available=catalog)
  if(any(!vapply(remaining,usable,logical(1)))) fail("installation_failed","Bioconductor preparation failed")
}
for(n in packages) if(nzchar(pins[[n]]) && as.character(packageVersion(n))!=pins[[n]]) fail("version_conflict",paste(n,"changed after installation"))
'''
