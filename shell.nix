
{ pkgs ? import <nixpkgs> { } }:

pkgs.mkShell {
  packages = [ pkgs.python313 pkgs.python313Packages.pip ];

  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib 
    pkgs.zlib             
    pkgs.zstd            
    pkgs.glib            
  ];
}
