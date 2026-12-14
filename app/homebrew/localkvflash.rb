class Localkvflash < Formula
  include Language::Python::Virtualenv

  desc "SSD-Backed KV-Cache, State Checkpoint & Cold Table Engine for Personal Computers"
  homepage "https://jfson.github.io/LocalKVFlash/"
  url "https://files.pythonhosted.org/packages/source/l/localkvflash/localkvflash-0.3.1.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_SHA256"
  license "MIT"

  depends_on "python@3.12"

  def install
    virtualenv_install_with_resources
  end

  test do
    assert_match "LocalKVFlash", shell_output("#{bin}/lkvf models")
  end
end
